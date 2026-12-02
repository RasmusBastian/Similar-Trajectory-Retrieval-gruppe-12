"""
All of TSMini's reads and writes go through the project database (docker compose service 'db'),
never through local files. Tables (database/db/init/02_data.sql and 03_tsmini.sql):

    data.dataset, data.trajectory, data.ground_truth   shared inputs (utils/data_loader.py)
    tsmini.file                                        trained model, keyed by path, e.g.
                                                       'exp/snapshots/beijing_20200_trajsimi_TSMini_frechet_best.pt'
    tsmini.embedding                                   one vector per trajectory (search.py embed)
    tsmini.training_log                                training logs (train_trajsimi.py)

Connection settings come from the PG* environment variables (default localhost:5433, user/password str).
"""
import io
import logging
import os
import time


def connect():
    import psycopg
    return psycopg.connect(
        host=os.environ.get('PGHOST', 'localhost'), port=os.environ.get('PGPORT', '5433'),
        user=os.environ.get('PGUSER', 'str'), password=os.environ.get('PGPASSWORD', 'str'),
        dbname=os.environ.get('PGDATABASE', 'trajectories'))


# ----------------------------------------------------------------------------- tsmini.file
def load_bytes(path):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT content FROM tsmini.file WHERE path = %s', (path,))
        row = cur.fetchone()
    if row is None:
        raise RuntimeError(f'{path} is not in tsmini.file; train the model first (train_trajsimi.py)')
    return bytes(row[0])


def save_bytes(path, data):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('INSERT INTO tsmini.file (path, size, content) VALUES (%s, %s, %s) '
                    'ON CONFLICT (path) DO UPDATE SET size = EXCLUDED.size, content = EXCLUDED.content',
                    (path, len(data), data))
    logging.info('[db] saved %s (%.1f MB) to tsmini.file', path, len(data) / 1e6)


def load_torch(path, map_location):
    import torch
    return torch.load(io.BytesIO(load_bytes(path)), map_location=map_location)


def save_torch(path, obj):
    import torch
    buf = io.BytesIO()
    torch.save(obj, buf)
    save_bytes(path, buf.getvalue())


# ----------------------------------------------------------------------------- tsmini.training_log
def save_log(file_name, content):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('INSERT INTO tsmini.training_log (file_name, content) VALUES (%s, %s) '
                    'ON CONFLICT (file_name) DO UPDATE SET content = EXCLUDED.content', (file_name, content))


class LogHandler(logging.Handler):
    """Logging handler that keeps the log in tsmini.training_log instead of a file.
    Written every `every` seconds and when logging shuts down, so a crashed run still leaves its log."""

    def __init__(self, file_name, every=60):
        super().__init__()
        self.file_name, self.every = file_name, every
        self.lines, self.last = [], 0.0
        self.setFormatter(logging.Formatter('[%(filename)s:%(lineno)s %(funcName)s()] -> %(message)s'))

    def emit(self, record):
        self.lines.append(self.format(record))
        if time.time() - self.last >= self.every:
            self.flush()

    def flush(self):
        if not self.lines:
            return
        self.last = time.time()
        try:
            save_log(self.file_name, '\n'.join(self.lines) + '\n')
        except Exception as e:  # never let logging stop training
            print(f'[db] could not save log {self.file_name}: {e}')

    def close(self):
        self.flush()
        super().close()
