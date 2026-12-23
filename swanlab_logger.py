"""在 SwanLab 独立环境中跟随训练日志，或重放已结束实验的 JSONL。"""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time


def watch_parent(parent):
    # 即使 SDK 卡在初始化或网络请求中，父进程消失后也只留有限的收尾时间。
    while os.getppid() == parent:
        time.sleep(1)
    time.sleep(20)
    os._exit(1)


def records(directory, parent):
    with (directory / 'metrics.jsonl').open('rb') as stream:
        while True:
            # 先检查结束状态再读到 EOF，避免最后一次写入与结束标志之间的竞态。
            finished = parent is None or os.getppid() != parent or (directory / 'done').exists()
            offset = stream.tell()
            line = stream.readline()
            if not line.endswith(b'\n'):
                if finished:
                    if line:
                        print(f'忽略未写完的末行，偏移量 {offset}', file=sys.stderr)
                    return
                stream.seek(offset)
                time.sleep(0.25)
                continue
            try:
                record = json.loads(line)
                yield record['step'], record['metrics']
            except (ValueError, KeyError, TypeError) as exc:
                print(f'跳过损坏的记录，偏移量 {offset}：{exc}', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--parent', type=int, help='训练主进程 PID')
    source.add_argument('--replay', action='store_true', help='从头重放到新实验，不等待新增数据')
    parser.add_argument('--mode', choices=('online', 'offline'))
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.parent is not None:
        threading.Thread(target=watch_parent, args=(args.parent,), daemon=True).start()

    print(f'SwanLab Python: {sys.executable}')
    import swanlab

    settings = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    output = directory
    if args.replay:
        output = Path(tempfile.mkdtemp(prefix='replay_', dir=directory.parent))
        settings['experiment_name'] += '_replay'
        print(f'重放日志目录 {output}')
    if args.mode:
        settings['mode'] = args.mode
    run = swanlab.init(project=settings['project'], experiment_name=settings['experiment_name'],
                       config=settings['config'], mode=settings['mode'], logdir=str(output))
    try:
        # 获取实验链接或回传状态失败时，仍然继续记录指标。
        try:
            status = run.mode
            if run.mode == 'online':
                status += f' {run.url}'
            elif settings['mode'] == 'online':
                status += '，未连接云端，请检查日志'
            print(status)
            temp = output / 'status.tmp'
            temp.write_text(status, encoding='utf-8')
            temp.replace(output / 'status.txt')
        except Exception as exc:
            print(f'无法回传实验状态：{exc}', file=sys.stderr)

        for step, metrics in records(directory, args.parent):
            run.log(metrics, step=step)
            print(f'已提交 step={step}，指标数 {len(metrics)}')
    finally:
        run.finish()


if __name__ == '__main__':
    main()
