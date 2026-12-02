/*
 * USB to EdgeTX 3.5mm Trainer (CPPM) Protocol Converter
 * Target: Arduino Uno R3 (ATmega328P @ 16 MHz)
 *
 * Physical Pinout (5-pin 3.5mm breakout plugged into [GND, 13, 12, 11, 10]):
 *   GND    -> Breakout Pin 1 (Sleeve / Outer Shell)
 *   Pin 13 -> Breakout Pin 2 (Tip - PPM Signal Output, PB5)
 *   Pin 12 -> Breakout Pin 3 (Ring 1 - kept high-Z INPUT)
 *   Pin 11 -> Breakout Pin 4 (Ring 2 - kept high-Z INPUT)
 *   Pin 10 -> Breakout Pin 5 (NC - kept high-Z INPUT)
 *
 * EdgeTX PPM Output:
 *   8 channels (0..7 -> EdgeTX TR1..TR8), 22.5 ms frame, 300 us pulse,
 *   positive polarity (idle LOW, 300 us HIGH separator pulses), 1000-2000 us.
 *
 * USB Serial Protocol (115200 baud, 8N1, newline-terminated ASCII):
 *   P <ch> <0..255>         Unsigned PWM (0 -> 1000 us, 255 -> 2000 us)
 *   S <ch> <-255..255>      Signed value (-255 -> 1000 us, 0 -> 1500 us, 255 -> 2000 us)
 *   D <ch> <0|1>            Digital / enable (0 -> 1000 us, 1 -> 2000 us)
 *   U <ch> <1000..2000>     Raw microseconds
 *   A <u0> ... <u7>         Bulk update all 8 channels (microseconds)
 *   H                       Heartbeat (feeds watchdog without changing channels)
 *   F                       Immediate failsafe / E-stop
 *   T <ms>                  Set watchdog timeout (0 = disabled, or 50..60000 ms)
 *   ?                       Query status (does not feed watchdog)
 */

#include <Arduino.h>
#include <avr/interrupt.h>
#include <avr/io.h>
#include <ctype.h>
#include <stdlib.h>

// ============================================================================
// User Configuration
// ============================================================================

constexpr uint32_t SERIAL_BAUD = 115200;

// Hardware pins (Ring 1/2 grounded LOW for TRS/TRRS compatibility; NC high-Z)
constexpr uint8_t PPM_PIN = 13; // PB5 (Breakout Pin 2 -> Tip)
constexpr uint8_t GROUNDED_RING_PINS[] = {12, 11}; // Ring 1 & Ring 2 -> GND
constexpr uint8_t HIGH_Z_PINS[] = {10};            // NC -> high-Z INPUT

// EdgeTX PPM timing parameters
constexpr uint8_t  NUM_CHANNELS     = 8;
constexpr uint16_t PPM_FRAME_US     = 22500; // 22.5 ms fixed frame length
constexpr uint16_t PPM_PULSE_US     = 300;   // 300 us separator pulse
constexpr uint16_t PPM_MIN_US       = 1000;  // Minimum channel pulse width
constexpr uint16_t PPM_CENTER_US    = 1500;  // Neutral channel pulse width
constexpr uint16_t PPM_MAX_US       = 2000;  // Maximum channel pulse width
constexpr uint16_t PPM_MIN_SYNC_US  = 3000;  // Safety floor for sync gap

// Set to 1 for positive polarity (idle LOW, 300 us HIGH pulses - EdgeTX default)
// Set to 0 for negative/inverted polarity (idle HIGH, 300 us LOW pulses)
#define PPM_POLARITY_POSITIVE 1

// Default watchdog timeout in milliseconds (0 disables watchdog)
constexpr uint32_t DEFAULT_WATCHDOG_MS = 500;
constexpr uint32_t MIN_WATCHDOG_MS     = 50;
constexpr uint32_t MAX_WATCHDOG_MS     = 60000;

// Safe channel outputs applied on boot, failsafe command (F), or watchdog expiry.
// Edit per-channel values as needed (e.g., 1000 us for throttle/enable switches).
constexpr uint16_t FAILSAFE_US[NUM_CHANNELS] = {
    1500, // CH0 (EdgeTX TR1)
    1500, // CH1 (EdgeTX TR2)
    1500, // CH2 (EdgeTX TR3)
    1500, // CH3 (EdgeTX TR4)
    1500, // CH4 (EdgeTX TR5)
    1500, // CH5 (EdgeTX TR6)
    1500, // CH6 (EdgeTX TR7)
    1500  // CH7 (EdgeTX TR8)
};

// ============================================================================
// Low-level Pin Macros (Uno R3: Digital Pin 13 == PB5)
// ============================================================================

#if !defined(__AVR_ATmega328P__)
#error "This sketch is configured for Arduino Uno R3 (ATmega328P, Pin 13 = PB5)."
#endif

#if PPM_POLARITY_POSITIVE
static inline void ppmDrivePulse() { PORTB |= _BV(PB5); }
static inline void ppmDriveIdle()  { PORTB &= ~_BV(PB5); }
#else
static inline void ppmDrivePulse() { PORTB &= ~_BV(PB5); }
static inline void ppmDriveIdle()  { PORTB |= _BV(PB5); }
#endif

// Timer1 runs with prescaler 8 at 16 MHz -> 2 ticks per microsecond (0.5 us/tick)
static inline uint16_t usToTicks(uint16_t us) {
    return static_cast<uint16_t>((us * 2U) - 1U);
}

// ============================================================================
// Shared PPM State (ISR <-> Main Loop)
// ============================================================================

// Written atomically by main loop; snapshotted by ISR at start of each frame
static volatile uint16_t pendingChannels[NUM_CHANNELS];

// Owned exclusively by Timer1 ISR
static uint16_t isrChannels[NUM_CHANNELS];
static uint8_t  isrChannelIdx  = 0;
static uint16_t isrFrameUsedUs = 0;
static bool     isrPulsePhase  = true; // true = next edge starts 300 us pulse

// Watchdog & serial parser state
static uint32_t watchdogTimeoutMs = DEFAULT_WATCHDOG_MS;
static uint32_t lastFeedMs        = 0;
static bool     inFailsafe        = true;

constexpr size_t LINE_BUF_SIZE = 96;
static char   lineBuf[LINE_BUF_SIZE];
static size_t lineLen      = 0;
static bool   lineOverflow = false;

// ============================================================================
// Timer1 Compare Match A ISR - Generates Jitter-Free CPPM on Pin 13 (PB5)
// ============================================================================

ISR(TIMER1_COMPA_vect) {
    if (isrPulsePhase) {
        // Start of separator pulse
        ppmDrivePulse();

        // Snapshot channel table atomically at the start of every new frame
        if (isrChannelIdx == 0) {
            for (uint8_t i = 0; i < NUM_CHANNELS; ++i) {
                isrChannels[i] = pendingChannels[i];
            }
            isrFrameUsedUs = 0;
        }

        OCR1A = usToTicks(PPM_PULSE_US);
        isrPulsePhase = false;
    } else {
        // End of separator pulse -> enter channel space or sync gap
        ppmDriveIdle();
        isrPulsePhase = true;

        if (isrChannelIdx < NUM_CHANNELS) {
            uint16_t chUs = isrChannels[isrChannelIdx];
            uint16_t spaceUs = chUs - PPM_PULSE_US;
            isrFrameUsedUs += chUs;
            OCR1A = usToTicks(spaceUs);
            isrChannelIdx++;
        } else {
            // Just ended the 9th (stop) pulse -> compute remaining sync gap
            uint16_t syncSpaceUs;
            uint16_t usedPlusStop = isrFrameUsedUs + PPM_PULSE_US;
            if (PPM_FRAME_US > usedPlusStop + PPM_MIN_SYNC_US) {
                syncSpaceUs = PPM_FRAME_US - usedPlusStop;
            } else {
                syncSpaceUs = PPM_MIN_SYNC_US;
            }
            OCR1A = usToTicks(syncSpaceUs);
            isrChannelIdx = 0;
        }
    }
}

// ============================================================================
// Channel Helpers
// ============================================================================

static void setChannelUs(uint8_t ch, uint16_t us) {
    noInterrupts();
    pendingChannels[ch] = us;
    interrupts();
}

static void setAllChannelsUs(const uint16_t values[NUM_CHANNELS]) {
    noInterrupts();
    for (uint8_t i = 0; i < NUM_CHANNELS; ++i) {
        pendingChannels[i] = values[i];
    }
    interrupts();
}

static void getAllChannelsUs(uint16_t out[NUM_CHANNELS]) {
    noInterrupts();
    for (uint8_t i = 0; i < NUM_CHANNELS; ++i) {
        out[i] = pendingChannels[i];
    }
    interrupts();
}

static void applyFailsafe() {
    setAllChannelsUs(FAILSAFE_US);
    inFailsafe = true;
}

static void feedWatchdog() {
    lastFeedMs = millis();
    inFailsafe = false;
}

// Scaling conversions
static uint16_t pwmToUs(uint8_t pwm) {
    // 0 -> 1000 us, 255 -> 2000 us (rounded)
    return static_cast<uint16_t>(
        PPM_MIN_US + ((static_cast<uint32_t>(pwm) * 1000UL + 127UL) / 255UL));
}

static uint16_t signedToUs(int16_t val) {
    // -255 -> 1000 us, 0 -> 1500 us, +255 -> 2000 us (symmetric, rounded)
    if (val >= 0) {
        return static_cast<uint16_t>(
            PPM_CENTER_US + ((static_cast<int32_t>(val) * 500L + 127L) / 255L));
    }
    return static_cast<uint16_t>(
        PPM_CENTER_US - ((static_cast<int32_t>(-val) * 500L + 127L) / 255L));
}

// ============================================================================
// Strict ASCII Command Parser
// ============================================================================

static const char *skipSpaces(const char *p) {
    while (*p == ' ' || *p == '\t') {
        ++p;
    }
    return p;
}

static bool parseLongToken(const char **cursor, long *outVal) {
    const char *p = skipSpaces(*cursor);
    if (*p == '\0') {
        return false;
    }
    char *endPtr = nullptr;
    long v = strtol(p, &endPtr, 10);
    if (endPtr == p) {
        return false;
    }
    // Token must end at whitespace or NUL
    if (*endPtr != '\0' && *endPtr != ' ' && *endPtr != '\t') {
        return false;
    }
    *outVal = v;
    *cursor = endPtr;
    return true;
}

static bool hasNoTrailingTokens(const char *p) {
    return *skipSpaces(p) == '\0';
}

static void printStatus() {
    uint16_t snap[NUM_CHANNELS];
    getAllChannelsUs(snap);

    Serial.print(F("STATUS "));
    Serial.print(inFailsafe ? F("FAILSAFE") : F("OK"));
    for (uint8_t i = 0; i < NUM_CHANNELS; ++i) {
        Serial.print(' ');
        Serial.print(snap[i]);
    }
    Serial.print(F(" WD="));
    Serial.println(watchdogTimeoutMs);
}

static void processLine(const char *line) {
    const char *p = skipSpaces(line);
    if (*p == '\0') {
        return; // Ignore empty lines
    }

    char cmd = static_cast<char>(toupper(static_cast<unsigned char>(*p)));
    ++p;

    // Require whitespace or end-of-line right after single-letter command
    if (*p != '\0' && *p != ' ' && *p != '\t') {
        Serial.println(F("ERR unknown_cmd"));
        return;
    }

    switch (cmd) {
        case '?': {
            if (!hasNoTrailingTokens(p)) {
                Serial.println(F("ERR syntax"));
                return;
            }
            // Deliberately does NOT feed watchdog
            printStatus();
            return;
        }

        case 'H': {
            if (!hasNoTrailingTokens(p)) {
                Serial.println(F("ERR syntax"));
                return;
            }
            feedWatchdog();
            return;
        }

        case 'F': {
            if (!hasNoTrailingTokens(p)) {
                Serial.println(F("ERR syntax"));
                return;
            }
            applyFailsafe();
            return;
        }

        case 'T': {
            long ms = 0;
            if (!parseLongToken(&p, &ms) || !hasNoTrailingTokens(p)) {
                Serial.println(F("ERR syntax"));
                return;
            }
            if (ms != 0 && (ms < static_cast<long>(MIN_WATCHDOG_MS) ||
                            ms > static_cast<long>(MAX_WATCHDOG_MS))) {
                Serial.println(F("ERR range"));
                return;
            }
            watchdogTimeoutMs = static_cast<uint32_t>(ms);
            feedWatchdog();
            return;
        }

        case 'P':
        case 'S':
        case 'D':
        case 'U': {
            long ch = 0;
            long val = 0;
            if (!parseLongToken(&p, &ch) || !parseLongToken(&p, &val) ||
                !hasNoTrailingTokens(p)) {
                Serial.println(F("ERR syntax"));
                return;
            }
            if (ch < 0 || ch >= NUM_CHANNELS) {
                Serial.println(F("ERR channel"));
                return;
            }

            uint16_t us = PPM_CENTER_US;
            if (cmd == 'P') {
                if (val < 0 || val > 255) {
                    Serial.println(F("ERR range"));
                    return;
                }
                us = pwmToUs(static_cast<uint8_t>(val));
            } else if (cmd == 'S') {
                if (val < -255 || val > 255) {
                    Serial.println(F("ERR range"));
                    return;
                }
                us = signedToUs(static_cast<int16_t>(val));
            } else if (cmd == 'D') {
                if (val != 0 && val != 1) {
                    Serial.println(F("ERR range"));
                    return;
                }
                us = (val == 1) ? PPM_MAX_US : PPM_MIN_US;
            } else { // 'U'
                if (val < static_cast<long>(PPM_MIN_US) ||
                    val > static_cast<long>(PPM_MAX_US)) {
                    Serial.println(F("ERR range"));
                    return;
                }
                us = static_cast<uint16_t>(val);
            }

            setChannelUs(static_cast<uint8_t>(ch), us);
            feedWatchdog();
            return;
        }

        case 'A': {
            uint16_t nextValues[NUM_CHANNELS];
            for (uint8_t i = 0; i < NUM_CHANNELS; ++i) {
                long val = 0;
                if (!parseLongToken(&p, &val)) {
                    Serial.println(F("ERR syntax"));
                    return;
                }
                if (val < static_cast<long>(PPM_MIN_US) ||
                    val > static_cast<long>(PPM_MAX_US)) {
                    Serial.println(F("ERR range"));
                    return;
                }
                nextValues[i] = static_cast<uint16_t>(val);
            }
            if (!hasNoTrailingTokens(p)) {
                Serial.println(F("ERR syntax"));
                return;
            }
            setAllChannelsUs(nextValues);
            feedWatchdog();
            return;
        }

        default:
            Serial.println(F("ERR unknown_cmd"));
            return;
    }
}

// ============================================================================
// Setup & Main Loop
// ============================================================================

static void initPpmTimer() {
    noInterrupts();

    // Stop Timer1 and reset registers
    TCCR1A = 0;
    TCCR1B = 0;
    TCNT1  = 0;

    // Seed initial ISR channel snapshot with failsafe values
    for (uint8_t i = 0; i < NUM_CHANNELS; ++i) {
        pendingChannels[i] = FAILSAFE_US[i];
        isrChannels[i]     = FAILSAFE_US[i];
    }
    isrChannelIdx  = 0;
    isrFrameUsedUs = 0;
    isrPulsePhase  = true;

    // Start first pulse after a short 1 ms idle settling period
    ppmDriveIdle();
    OCR1A = usToTicks(1000);

    // Clear any pending compare match flag, enable Compare Match A interrupt
    TIFR1  = _BV(OCF1A);
    TIMSK1 = _BV(OCIE1A);

    // CTC mode (WGM12 = 1) + Prescaler 8 (CS11 = 1) -> 2 MHz (0.5 us/tick)
    TCCR1B = _BV(WGM12) | _BV(CS11);

    interrupts();
}

void setup() {
    // Ground Ring 1 (D12) and Ring 2 (D11) LOW so TRS/TRRS cables act like mono TS
    for (uint8_t i = 0; i < sizeof(GROUNDED_RING_PINS); ++i) {
        digitalWrite(GROUNDED_RING_PINS[i], LOW);
        pinMode(GROUNDED_RING_PINS[i], OUTPUT);
    }

    // Keep unused NC pin (D10) strictly high-impedance (no pull-up)
    for (uint8_t i = 0; i < sizeof(HIGH_Z_PINS); ++i) {
        pinMode(HIGH_Z_PINS[i], INPUT);
        digitalWrite(HIGH_Z_PINS[i], LOW);
    }

    // Configure PPM output pin (Pin 13 -> Tip) to idle level immediately
    pinMode(PPM_PIN, OUTPUT);
    ppmDriveIdle();

    inFailsafe = true;
    lastFeedMs = millis();

    initPpmTimer();

    Serial.begin(SERIAL_BAUD);
    Serial.println(F("READY"));
}

void loop() {
    // Drain available serial bytes without blocking
    while (Serial.available() > 0) {
        int raw = Serial.read();
        if (raw < 0) {
            break;
        }
        char c = static_cast<char>(raw);

        if (c == '\r') {
            continue;
        }
        if (c == '\n') {
            if (lineOverflow) {
                Serial.println(F("ERR line_too_long"));
                lineOverflow = false;
                lineLen = 0;
            } else {
                lineBuf[lineLen] = '\0';
                processLine(lineBuf);
                lineLen = 0;
            }
            continue;
        }

        if (!lineOverflow) {
            if (lineLen < LINE_BUF_SIZE - 1) {
                lineBuf[lineLen++] = c;
            } else {
                lineOverflow = true;
            }
        }
    }

    // Watchdog check (safe unsigned subtraction handles millis() wraparound)
    if (watchdogTimeoutMs > 0 && !inFailsafe) {
        if ((millis() - lastFeedMs) >= watchdogTimeoutMs) {
            applyFailsafe();
        }
    }
}
