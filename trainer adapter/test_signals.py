import time
import math
from edgetx_trainer import EdgeTXTrainer

with EdgeTXTrainer("COM3") as trainer:
    try:
        while True:
            trainer.set_signed(0, int(100 * math.sin(time.time())))
            trainer.set_signed(1, int(100 * math.sin(time.time())))
            trainer.set_signed(2, int(100 * math.sin(time.time())))
            trainer.set_signed(3, int(100 * math.sin(time.time())))
            trainer.set_signed(4, int(100 * math.sin(time.time())))
            trainer.set_signed(5, int(100 * math.sin(time.time())))
            trainer.set_signed(6, int(100 * math.sin(time.time())))
            trainer.set_signed(7, int(100 * math.sin(time.time())))
            print(trainer.status())
            time.sleep(0.05)  # 20 Hz update rate
    except KeyboardInterrupt:
        pass