"""Resolve the local dataset destination independently of the Git repository."""
from pathlib import Path
import os


def data_root():
    config = Path(__file__).resolve().parents[1] / 'data/local-root.txt'
    location = os.environ.get('PAIN_DATA_ROOT', '').strip()
    if not location and config.exists():
        location = config.read_text(encoding='utf-8-sig').strip()
    if not location:
        raise RuntimeError('Set PAIN_DATA_ROOT or data/local-root.txt to your external dataset directory.')
    root = Path(location).expanduser()
    if not root.is_absolute() or root.resolve().drive.upper() == 'C:':
        raise ValueError('Use an absolute dataset path outside C: to preserve system disk space.')
    return root.resolve()
