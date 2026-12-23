"""在训练环境执行 python tests/test_swanlab.py，显式加 --online 才创建云端实验。"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from unittest.mock import Mock, patch

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import driver


# 只在独立解释器里读取 SwanLab 0.10.7 的落盘结果，核对实际写入的标量。
CHECK_STORE = """
import json, sys
from pathlib import Path
from swanlab.proto.swanlab.record.v1.record_pb2 import Record
from swanlab.sdk.internal.core_python.store import DataStoreReader

directory = Path(sys.argv[1])
store, = directory.rglob('run-*.swanlab')
reader = DataStoreReader()
reader.open(store)
records = [Record.FromString(raw) for raw in reader]
reader.close()
assert any(r.HasField('finish') for r in records)
actual = [(r.scalar.step, r.scalar.key, r.scalar.value.number)
          for r in records if r.HasField('scalar')]
expected = [(r['step'], key, value) for r in json.loads(sys.argv[2])
            for key, value in r['metrics'].items()]
assert sorted(actual) == sorted(expected), actual
print('SwanLab store OK:', len(actual), 'scalars')
"""


def check_logging(root, mode):
    print('Training Python:', sys.executable)
    assert not driver.ray.is_initialized()
    python = Path(driver.SWANLAB_PYTHON).expanduser()
    with patch.object(driver, 'train_path', root), patch.object(driver, 'SWANLAB_MODE', mode), \
            patch.object(driver, 'USE_SWANLAB', True), \
            patch.dict(os.environ, PYTHONPATH='/invalid', PYTHONHOME='/invalid'):
        logger = driver.init_swanlab('ariadne_smoke_' + time.strftime('%Y%m%d_%H%M%S'))
    process = logger.process
    assert process is not None
    log = logger.directory / 'logger.log'
    expected = []
    try:
        with driver.SummaryWriter(root) as writer:
            for step in (32, 64, 96):
                row = {tag: float(step + i) for i, tag in enumerate(driver.TENSORBOARD_METRIC_TAGS)}
                row.update({'Perf/Reward': step / 4, 'Perf/Travel Distance': 1200 + step,
                            'Perf/Explored Rate': step / 128})
                data = np.tile(list(row.values()), (driver.SUMMARY_WINDOW, 1)).astype(np.float32)
                data[0, 0] = np.nan
                data[0, 1] -= 1
                data[1, 1] += 1
                # The three rollout means are separate from replay-derived training data.
                selected = np.zeros(driver.ACTION_FEATURE_DIM)
                for tag, index in driver.VISITATION_METRICS.items():
                    if index is not None:
                        selected[index] = (step + index) / 128
                        row[tag] = float(selected[index])
                driver.writeToTensorBoard(writer, data, np.int64(step), selected_mean=selected, swanlab_run=logger)
                expected.append(dict(step=step, metrics=row))
                assert list(map(json.loads, logger.metrics_path.read_text().splitlines())) == expected
                if step == 32:  # 验证训练结束之前子进程已增量消费第一行。
                    deadline = time.monotonic() + 30
                    while '已提交 step=32' not in log.read_text():
                        assert process.poll() is None and time.monotonic() < deadline, log.read_text()
                        time.sleep(0.1)
    finally:
        logger.finish()
    assert process.returncode == 0, log.read_text()
    assert f'SwanLab Python: {python}' in log.read_text()
    assert (logger.directory / 'status.txt').read_text().startswith(mode), log.read_text()
    assert 'swanlab' not in sys.modules
    tb = EventAccumulator(root).Reload()
    assert set(tb.Tags()['scalars']) == set(row)
    for tag in row:
        assert [(e.step, e.value) for e in tb.Scalars(tag)] == [(r['step'], r['metrics'][tag]) for r in expected]
    if mode == 'offline':
        script = Path(driver.__file__).with_name('swanlab_logger.py')
        subprocess.run([python, '-I', script, logger.directory, '--replay', '--mode', 'offline'],
                       check=True, timeout=30)
        replay, = logger.directory.parent.glob('replay_*')
        for directory in (logger.directory, replay):
            subprocess.run([python, '-I', '-c', CHECK_STORE, directory, json.dumps(expected)],
                           check=True, timeout=30)
    print('TensorBoard + JSONL + SwanLab OK')


def test_offline():
    with tempfile.TemporaryDirectory() as root:
        check_logging(root, 'offline')


def test_fallback():
    with tempfile.TemporaryDirectory() as root, patch.object(driver, 'train_path', root):
        with patch.object(driver, 'USE_SWANLAB', False), patch('driver.subprocess.Popen') as popen:
            assert driver.init_swanlab('disabled') is None
            popen.assert_not_called()
        with patch.object(driver, 'USE_SWANLAB', True), patch.object(driver, 'SWANLAB_PYTHON', root + '/missing'):
            logger = driver.init_swanlab('missing')
            assert logger.process is None
            writer = Mock()
            driver.writeToTensorBoard(writer, [[1, np.inf, -np.inf], [np.nan, 2, 3]], 32, swanlab_run=logger)
            logger.finish()
            writer.add_scalar.assert_called_once_with(tag='Perf/Reward', scalar_value=1.0, global_step=32)
            assert json.loads(logger.metrics_path.read_text()) == {'step': 32, 'metrics': {'Perf/Reward': 1.0}}
    print('Disabled + missing Python + invalid values OK')


def test_partial_line():
    from swanlab_logger import records

    with tempfile.TemporaryDirectory() as root:
        directory = Path(root)
        path = directory / 'metrics.jsonl'
        path.write_bytes(b'{"step":32,"metrics":')

        def complete_line(_):
            with path.open('ab') as output:
                output.write(b'{"Perf/Reward":1.5}}\n')
            (directory / 'done').touch()

        with patch('swanlab_logger.time.sleep', side_effect=complete_line):
            assert list(records(directory, os.getppid())) == [(32, {'Perf/Reward': 1.5})]
    print('Partial line + final drain OK')


def test_child_failure():
    with tempfile.TemporaryDirectory() as root, patch.object(driver, 'train_path', root), \
            patch.object(driver, 'USE_SWANLAB', True), patch.object(driver, 'SWANLAB_MODE', 'offline'):
        first = driver.init_swanlab('same_name')
        first.process.kill()
        first.process.wait(timeout=5)
        first.log({'Perf/Reward': 1.0}, 32)
        first.log({'Perf/Reward': 2.0}, 64)
        first.finish()
        assert [json.loads(s)['step'] for s in first.metrics_path.read_text().splitlines()] == [32, 64]

        # 暂停独立子进程，模拟网络卡住且无法响应 terminate。
        second = driver.init_swanlab('same_name')
        process = second.process
        try:
            process.send_signal(signal.SIGSTOP)
            second.finish(timeout=0.1)
            assert process.poll() is not None
            assert second.directory != first.directory and not second.metrics_path.read_bytes()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
    print('Child crash + shutdown timeout + directory isolation OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--online', action='store_true')
    if parser.parse_args().online:
        with tempfile.TemporaryDirectory() as root:
            check_logging(root, 'online')
    else:
        test_partial_line()
        test_fallback()
        test_child_failure()
        test_offline()
