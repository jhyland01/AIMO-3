#!/usr/bin/env python3
"""
Reusable notebook cell editor. Works directly on .ipynb JSON to avoid corruption.

Usage:
    # Replace entire cell content by cell index (0-based):
    python3 nb_edit.py replace-cell <notebook> <cell_index> <content_file>

    # String replace within a cell:
    python3 nb_edit.py str-replace <notebook> <cell_index> <old_file> <new_file>

    # Dump a cell to stdout or file:
    python3 nb_edit.py dump-cell <notebook> <cell_index> [output_file]

    # Find cell index by content substring:
    python3 nb_edit.py find-cell <notebook> <substring>
"""
import json
import sys


def load_notebook(path):
    with open(path) as f:
        return json.load(f)


def save_notebook(nb, path):
    with open(path, 'w') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)


def source_to_str(cell):
    return ''.join(cell['source'])


def str_to_source(text):
    """Convert a string back to notebook source format (list of lines with \\n)."""
    lines = text.split('\n')
    result = []
    for i, line in enumerate(lines):
        if i < len(lines) - 1:
            result.append(line + '\n')
        else:
            # Last line: only add if non-empty
            if line:
                result.append(line)
    return result


def cmd_dump_cell(args):
    nb_path, cell_idx = args[0], int(args[1])
    nb = load_notebook(nb_path)
    src = source_to_str(nb['cells'][cell_idx])
    if len(args) > 2:
        with open(args[2], 'w') as f:
            f.write(src)
        print(f'Dumped cell {cell_idx} ({len(src)} chars) to {args[2]}')
    else:
        print(src)


def cmd_find_cell(args):
    nb_path, substring = args[0], args[1]
    nb = load_notebook(nb_path)
    for i, cell in enumerate(nb['cells']):
        src = source_to_str(cell)
        if substring in src:
            preview = src[:80].replace('\n', '\\n')
            print(f'Cell {i}: {preview}...')


def cmd_replace_cell(args):
    nb_path, cell_idx, content_file = args[0], int(args[1]), args[2]
    nb = load_notebook(nb_path)

    with open(content_file) as f:
        new_content = f.read()

    old_src = source_to_str(nb['cells'][cell_idx])
    nb['cells'][cell_idx]['source'] = str_to_source(new_content)
    save_notebook(nb, nb_path)

    # Verify
    nb2 = load_notebook(nb_path)
    verify = source_to_str(nb2['cells'][cell_idx])
    if verify == new_content:
        print(f'OK: Cell {cell_idx} replaced ({len(old_src)} -> {len(new_content)} chars)')
    else:
        print(f'WARN: Cell {cell_idx} written but verify mismatch ({len(verify)} vs {len(new_content)} chars)')


def cmd_str_replace(args):
    nb_path, cell_idx, old_file, new_file = args[0], int(args[1]), args[2], args[3]
    nb = load_notebook(nb_path)

    with open(old_file) as f:
        old_str = f.read()
    with open(new_file) as f:
        new_str = f.read()

    src = source_to_str(nb['cells'][cell_idx])
    count = src.count(old_str)

    if count == 0:
        print(f'ERROR: old_str not found in cell {cell_idx}')
        # Debug: show first 5 lines of old_str and whether each exists
        for i, line in enumerate(old_str.split('\n')[:8]):
            status = 'OK' if line in src else 'MISS'
            print(f'  Line {i} {status}: {repr(line[:70])}')
        sys.exit(1)
    elif count > 1:
        print(f'ERROR: old_str found {count} times in cell {cell_idx} (need exactly 1)')
        sys.exit(1)

    new_src = src.replace(old_str, new_str, 1)
    nb['cells'][cell_idx]['source'] = str_to_source(new_src)
    save_notebook(nb, nb_path)

    # Verify
    nb2 = load_notebook(nb_path)
    verify = source_to_str(nb2['cells'][cell_idx])
    if new_str in verify and old_str not in verify:
        print(f'OK: Replaced in cell {cell_idx} ({len(old_str)} -> {len(new_str)} chars)')
    else:
        print(f'WARN: Replacement may have issues')


COMMANDS = {
    'dump-cell': cmd_dump_cell,
    'find-cell': cmd_find_cell,
    'replace-cell': cmd_replace_cell,
    'str-replace': cmd_str_replace,
}

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        sys.exit(1)
    COMMANDS[sys.argv[1]](sys.argv[2:])
