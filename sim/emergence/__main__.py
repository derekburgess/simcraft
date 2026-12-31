import argparse
from pathlib import Path
import tempfile

from .run import execute, PROFILES


def main():
    parser = argparse.ArgumentParser(description='EMG-001 graph experiment')
    parser.add_argument('action', choices=['calibrate', 'run', 'analyze'])
    parser.add_argument('--profile', choices=PROFILES, default='smoke')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--jobs', type=int, default=6)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = args.out or Path(tempfile.mkdtemp(prefix='emg001-'))
    print(out, flush=True)
    if args.action == 'analyze':
        if not args.input:
            parser.error('analyze requires --input')
        from .analysis import analyze

        analyze(args.input, out)
    else:
        execute(
            out, 'calibration' if args.action == 'calibrate' else args.profile, args.jobs, args.resume
        )


if __name__ == '__main__':
    main()
