"""Initialize one shared vision model for forked campaign workers."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import cv2

from vision.yolo import Detector
from autonomy.benchmark import digest as canonical


def execute(jobs, workers, worker):
    global NET
    cv2.setNumThreads(1)
    NET = Detector()
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("fork")
    ) as pool:
        results = [pool.submit(worker, *job) for job in jobs]
        for i, p in enumerate(as_completed(results)):
            print("FINISHED", i + 1, p.result(), flush=True)
