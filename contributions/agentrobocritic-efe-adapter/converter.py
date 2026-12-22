"""Project the pinned OAR AgentRoboCritic subset into ShareRUA locally (Python 3.10+).

The recorded programs are inert data. Never invoke commands from a trajectory.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

REVISION = 'c67e353cae63b98cc642586cab3c7742476f38ae'
ROOT = ('https://huggingface.co/datasets/open-agentic-robotics/OpenAgenticRobotics/'
        f'resolve/{REVISION}/sources/agentrobocritic/')
TEXT = 'episodes-00000.jsonl.gz'
MEDIA = 'media-00000.tar'
HASHES = {
    TEXT: '8999ffe374645aa65898e2d6352cbb38940ef78c75baf9ed28a0edf82ccdc611',
    MEDIA: 'c590ae864d04dc97591d8808026e820aab83d394d21049e2b312cbecf3261f7f',
}
REVIEW = {'oar_arc_0021', 'oar_arc_0084', 'oar_arc_0219', 'oar_arc_0565', 'oar_arc_0658'}
ERROR = re.compile(r'^(?:Traceback \(most recent|Process exited with code [1-9]|Command failed|Error:|Exit code: [1-9]|Tool execution failed)', re.I | re.M)
FIELDS = {
    'exec': {'input': 'string'}, 'wait': {'cell_id': 'string', 'yield_time_ms': 'integer'},
    'sleep': {'duration_ms': 'integer'}, 'Read': {'file_path': 'string'},
    'Bash': {'command': 'string', 'description': 'string'},
}


def checked(cache, filename):
    path = cache / filename
    if not path.exists():
        part = path.with_suffix(path.suffix + '.part')
        with urlopen(ROOT + filename, timeout=120) as response, part.open('wb') as out:
            shutil.copyfileobj(response, out, 1024 * 1024)
    else:
        part = path
    h = hashlib.sha256()
    with part.open('rb') as f:
        for block in iter(lambda: f.read(2 ** 20), b''):
            h.update(block)
    if h.hexdigest() != HASHES[filename]:
        raise ValueError(f'Unexpected digest for {filename}')
    if part != path:
        part.replace(path)
    return path


def selected(ep):
    if ep['recording_scope'] != 'complete_episode' or ep['result']['outcome'] != 'success':
        return False
    if ep['annotations'] or ep['episode_id'] == 'oar_arc_0064':  # A tool receipt exposes a host path.
        return False
    seen_image = seen_note = False
    for event in ep['trajectory']:
        parts = event.get('content', [])
        if event['role'] == 'tool' and any(p['type'] == 'image' for p in parts):
            seen_image = True
        if event['role'] == 'assistant':
            if seen_note and event.get('tool_calls'):
                return True
            if seen_image and any(p['type'] == 'text' and p['text'].strip() for p in parts):
                seen_note = True
    return False


def image(block, media, out):
    # Read only an image byte range. Never unpack the tar or evidence archives.
    start, size = block['offset'], block['length']
    if start < 0 or size <= 0 or start + size > os.fstat(media.fileno()).st_size:
        raise ValueError('Invalid media range')
    media.seek(start)
    data = media.read(size)
    sha = hashlib.sha256(data).hexdigest()
    if len(data) != size or sha != block['sha256']:
        raise ValueError('Observation digest mismatch')
    if data.startswith(b'\x89PNG\r\n\x1a\n'):
        suffix = '.png'
    elif data.startswith(b'\xff\xd8\xff'):
        suffix = '.jpg'
    else:
        raise ValueError('Unsupported image format')
    path = Path('frames') / (sha + suffix)
    if not (out / path).exists():
        (out / path).write_bytes(data)
    return {'type': 'image', 'image': path.as_posix()}


def convert(ep, media, out):
    messages = []
    pending = {}
    names = set()
    rejected = set()
    calls = set()
    last_call = -1
    for event in ep['trajectory']:
        role = event['role']
        if role == 'system':
            continue
        parts = event.get('content', [])
        if role == 'user' and parts[0]['text'].lstrip().startswith('<environment_context>'):
            continue
        if role not in ('user', 'assistant', 'tool'):
            raise ValueError(role)
        if any(p['type'] not in ('text', 'image') for p in parts):
            raise ValueError('Unexpected dialogue block')
        content = [image(p, media, out) if p['type'] == 'image' else
                   {'type': 'text', 'text': p['text']} for p in parts]
        message = {'role': role, 'content': content or ''}
        if role == 'assistant':
            if any(p['type'] != 'text' for p in content):
                raise ValueError('Unexpected assistant media')
            message['content'] = ''.join(p['text'] for p in content)
            if event.get('tool_calls'):
                last_call = len(messages)
                message['tool_calls'] = event['tool_calls']
                for call in message['tool_calls']:
                    key, name = call['id'], call['function']['name']
                    if not key or key in calls or name not in FIELDS:
                        raise ValueError('Invalid tool call')
                    calls.add(key)
                    names.add(name)
                    pending[key] = last_call
        if role == 'tool':
            key = event['tool_call_id']
            message['tool_call_id'] = key
            parent = pending.pop(key)
            if event.get('execution_status') == 'error' or any(ERROR.search(p.get('text', '')) for p in content):
                rejected.add(parent)
        messages.append(message)
    if pending or not messages or messages[0]['role'] != 'user':
        raise ValueError('Invalid call/reply history')
    # Preserve failed attempts and terminal summaries as context, not decision targets.
    targets = [i for i, m in enumerate(messages) if m['role'] == 'assistant' and i <= last_call and i not in rejected]
    tools = [{'type': 'function', 'function': {'name': name, 'parameters': {
        'type': 'object', 'properties': {k: {'type': v} for k, v in FIELDS[name].items()}}}} for name in sorted(names)]
    task = ep['task']
    actor = ep['actors'][0]
    meta = dict(benchmark='custom_agentrobocritic_efe', suite_or_task=task['name'],
                layout_id=task['instance_id'], suite=task['suite'], model=actor['model'],
                split='eval', success=True, outcome_tier='success_complete',
                source_episode_id=ep['episode_id'], source_revision=REVISION)
    return dict(uid='arc-' + ep['episode_id'], tools=tools, messages=messages, supervise=targets, meta=meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New local output directory')
    parser.add_argument('--all', action='store_true', help='Convert the complete selected subset instead of the five review episodes')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Use a new output directory')
    args.cache.mkdir(parents=True, exist_ok=True)
    text, media = checked(args.cache, TEXT), checked(args.cache, MEDIA)
    (args.out / 'frames').mkdir(parents=True)
    for filename in ('contract.json', 'submission.json'):
        shutil.copyfile(Path(__file__).with_name(filename), args.out / filename)
    counts = Counter()
    with gzip.open(text, 'rt', encoding='utf-8') as stream, media.open('rb') as archive, \
            (args.out / 'rollouts.jsonl').open('x', encoding='utf-8', newline='\n') as dest:
        for ep in map(json.loads, stream):
            if not args.all and ep['episode_id'] not in REVIEW:
                continue
            if not selected(ep):
                continue
            row = convert(ep, archive, args.out)
            counts[row['meta']['layout_id']] += 1
            dest.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    expected = 397 if args.all else len(REVIEW)
    if sum(counts.values()) != expected or max(counts.values()) > 10:
        raise ValueError('Unexpected selection or layout count')
    print(f'{expected} episodes across {len(counts)} instances')


if __name__ == '__main__':
    main()
