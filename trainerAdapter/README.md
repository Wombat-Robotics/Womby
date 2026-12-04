# USB to EdgeTX 3.5mm Trainer Adapter

Converts indexed robot control commands sent over USB serial into an **8-channel EdgeTX 3.5mm Trainer (CPPM)** signal on an **Arduino Uno R3**.

## Features

- **Hardware-timed CPPM output** using ATmega328P Timer1 CTC (`0.5 µs` resolution, `22.5 ms` fixed frame, `300 µs` pulse, positive polarity, `1000–2000 µs` channel range).
- **Direct header mounting** for a 5-pin 3.5mm breakout on Arduino pins `[GND, 13, 12, 11, 10]`, keeping unused ring/NC pins strictly high-impedance (`INPUT`, no pull-up).
- **Typed ASCII serial protocol** (`115200` baud) supporting unsigned PWM (`0..255`), signed motor/stick (`-255..255`), digital/enable (`0|1`), raw microseconds (`1000..2000`), and atomic 8-channel bulk frames.
- **Built-in safety watchdog** (`500 ms` default) that snaps all 8 channels to a configurable `FAILSAFE_US[8]` table on boot, E-stop (`F`), or host disconnect.
- **Python client library & interactive CLI** (`edgetx_trainer.py`) with an automatic background heartbeat thread.

---

## Hardware Wiring (Arduino Uno R3)

Plug the 5-pin 3.5mm breakout directly into the top header pins **`GND`, `13`, `12`, `11`, `10`** in numerical order:

| Arduino Uno R3 Pin | Breakout Pin | 3.5mm Contact | Firmware Mode |
| --- | --- | --- | --- |
| `GND` | Pin 1 | Sleeve (Outer Shell) | Ground |
| `D13` (`PB5`) | Pin 2 | **Tip** | `OUTPUT` — PPM signal |
| `D12` | Pin 3 | Ring 1 (3rd from tip) | `INPUT` (high-Z, no pull-up) |
| `D11` | Pin 4 | Ring 2 (2nd from tip) | `INPUT` (high-Z, no pull-up) |
| `D10` | Pin 5 | NC (no continuity) | `INPUT` (high-Z, no pull-up) |

> **Electrical & Cable Notes**
> - **Cable:** Use a standard **3.5mm mono (TS)** or **stereo (TRS)** male-to-male cable into the EdgeTX radio's DSC/Trainer jack (Tip = PPM, Sleeve = GND). Pins `D12`, `D11`, and `D10` are kept strictly high-impedance so a mono TS plug shorting the ring contacts to sleeve (GND) will never short an Arduino pin.
> - **5V vs. 3.3V Logic:** Arduino Uno R3 outputs **5V** on `D13`. Most modern EdgeTX radios (RadioMaster TX16S, Boxer, Pocket, Zorro, FrSky QX7, etc.) have 5V-tolerant or resistor-protected DSC inputs, but check your specific radio's documentation. If your radio requires strict 3.3V logic, add a simple inline `1 kΩ–4.7 kΩ` series resistor or a `1.8 kΩ / 3.3 kΩ` voltage divider on the Tip line.
> - **Bootloader Blink:** On USB connect/reset, the Uno bootloader briefly blinks `D13` for ~1–2 seconds before starting the sketch and outputting valid PPM. EdgeTX ignores invalid pulses until valid PPM frames begin.

---

## Flashing the Firmware

1. Open [edgetx_trainer_adapter.ino](edgetx_trainer_adapter/edgetx_trainer_adapter.ino) in the **Arduino IDE**.
2. Review `FAILSAFE_US[8]` near the top of the sketch and customize per-channel safe defaults if needed (default is `1500 µs` on all 8 channels; e.g., set an enable or throttle channel to `1000 µs`).
3. Select **Tools → Board → Arduino Uno** and your Uno's COM port.
4. Click **Upload**.

---

## USB Serial Protocol

- **Port settings:** `115200` baud, 8N1, ASCII, newline-terminated (`\n`; `\r` is ignored).
- **Channel indexing:** `0` through `7`, mapping directly to EdgeTX trainer inputs **`TR1` through `TR8`**.
- **Command letters:** Case-insensitive (`p` or `P`, etc.).

| Command | Meaning | Mapping to PPM | Feeds Watchdog? |
| --- | --- | --- | --- |
| `P <ch> <0..255>` | Unsigned PWM (e.g., wheel speed) | `0` → `1000 µs`, `255` → `2000 µs` | Yes |
| `S <ch> <-255..255>` | Signed / bidirectional | `-255` → `1000 µs`, `0` → `1500 µs`, `+255` → `2000 µs` | Yes |
| `D <ch> <0\|1>` | Digital / enable switch | `0` → `1000 µs`, `1` → `2000 µs` | Yes |
| `U <ch> <1000..2000>` | Raw microseconds | Direct passthrough (`1000–2000 µs`) | Yes |
| `A <u0> ... <u7>` | Bulk atomic update of all 8 channels | Each in `1000–2000 µs` | Yes |
| `H` | Heartbeat | Holds current channels, resets watchdog | Yes |
| `F` | Immediate failsafe / E-stop | Snaps all channels to `FAILSAFE_US[8]` | No (enters failsafe) |
| `T <ms>` | Override watchdog timeout | `0` = disabled, or `50..60000` ms | Yes |
| `?` | Query status | Prints `STATUS <OK\|FAILSAFE> <u0> ... <u7> WD=<ms>` | **No** |

### Serial Responses

- On boot: `READY`
- On valid control commands (`P`, `S`, `D`, `U`, `A`, `H`, `F`, `T`): **silent** (prevents RX buffer buildup during high-rate Python control loops).
- On errors: `ERR unknown_cmd`, `ERR syntax`, `ERR channel`, `ERR range`, or `ERR line_too_long`.
- On `?`: `STATUS OK 2000 1500 1500 1500 2000 1500 1500 1500 WD=500`

### Quick Manual Test in Arduino Serial Monitor

Set baud rate to **115200** and line ending to **Newline**:

```text
T 0
P 0 255
D 4 1
?
F
```

*(Note: `T 0` disables the 500 ms watchdog temporarily so you can type commands slowly by hand. Power-cycling or sending `T 500` restores the 500 ms watchdog.)*

---

## Python Client & Interactive CLI

### Install dependency

```bash
pip install -r requirements.txt
```

### Interactive CLI

```bash
# Find your Arduino's COM port
python edgetx_trainer.py --list

# Launch interactive test shell (automatic 150 ms background heartbeat)
python edgetx_trainer.py --port COM3

# Run a sine-wave test sweep on CH0 (EdgeTX TR1)
python edgetx_trainer.py --port COM3 --sweep 0
```

### Python Library Example

```python
import time
from edgetx_trainer import EdgeTXTrainer

with EdgeTXTrainer("COM3") as trainer:
    trainer.set_digital(4, True)   # CH4 (TR5): Enable pin UP (2000 us)
    trainer.set_pwm(0, 255)        # CH0 (TR1): Left wheel PWM 255 (2000 us)
    trainer.set_signed(1, -128)    # CH1 (TR2): Right wheel reverse (~1249 us)
    print(trainer.status())
    time.sleep(1.0)
# Exiting the `with` block automatically triggers failsafe (`F`) and closes the port.
```

---

## EdgeTX Radio Setup

1. Plug the 3.5mm cable from the Arduino breakout into your EdgeTX radio's **DSC / Trainer** jack.
2. Open **Model Settings → Trainer** and set **Mode** to **`Master/Jack`**.
3. Open **Radio Settings → Trainer** (global Trainer calibration screen):
   - You should see live values for `CH1–CH8` (`TR1–TR8`) near `0.0` (with default `1500 µs` neutral).
   - Run `python edgetx_trainer.py --port COM3 --sweep 0` to verify `TR1` sweeps smoothly from `-100` to `+100`.
   - Click **`[Cal]`** while all channels are centered (`1500 µs`) to zero any minor clock offset.
4. Assign `TR1`–`TR8` in your model's **Mixes** (or enable Trainer override via **Special Functions → Trainer** mapped to a safety switch on the radio so you can always take back manual control!).
5. **If channels read erratic or don't lock:** Flip `#define PPM_POLARITY_POSITIVE 0` in [edgetx_trainer_adapter.ino](edgetx_trainer_adapter/edgetx_trainer_adapter.ino) and re-upload.
