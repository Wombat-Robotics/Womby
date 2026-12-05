import time
import math
from edgetx_trainer import EdgeTXTrainer

with EdgeTXTrainer("COM3") as trainer:
    try:
        while True:
            trainer.set_signed(0, int(100))
            trainer.set_signed(1, int(100))
            print(trainer.status())
            time.sleep(0.05)  # 20 Hz update rate
    except KeyboardInterrupt:
        pass