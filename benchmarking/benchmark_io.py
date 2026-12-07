"""Terminal and CSV helpers shared by the Jetson benchmarks."""
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFACTOR = HERE.parent / 'refactor'


def read_pair(prompt):
    while True:
        response = input(prompt).strip()
        if response.lower() == 'quit':
            return None
        try:
            x, y = map(float, response.replace(',', ' ').split())
            if math.isfinite(x) and math.isfinite(y):
                return x, y
        except ValueError:
            pass
        print('Enter two finite numbers in millimeters, or quit.')


@contextmanager
def open_csv(name, columns, directory=HERE):
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    path = directory / f'{name}_{timestamp}.csv'
    with path.open('x', newline='', buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        print(f'Saving to {path}')
        yield writer
