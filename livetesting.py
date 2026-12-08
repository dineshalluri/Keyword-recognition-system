#!/usr/bin/env python
# ==============================================================================
# KWS EYEWEAR PRO - DUAL-MODE LIVE TESTING & MCU DIAGNOSTICS SYSTEM
# ==============================================================================
# Description: Fulfills edge deployment live testing in two modes:
#   1. PC MIC MODE (--mode local): Runs live KWS directly on PC using PyTorch/TFLite
#   2. SERIAL MONITOR MODE (--mode serial): Connects to MCU over USB, parses serial 
#      arrays like [1 0 0 ], and visualizes the keyword spotter status.
# ==============================================================================

import os
import sys
import time
import argparse
import collections
import threading

# ANSI Colors for terminal visualization
GREEN = "\033[1;32m"
RED = "\033[1;31m"
BLUE = "\033[1;34m"
YELLOW = "\033[1;33m"
CYAN = "\033[1;36m"
MAGENTA = "\033[1;35m"
WHITE = "\033[1;37m"
RESET = "\033[0m"
BOLD = "\033[1m"
UNDERLINE = "\033[4m"
CLEAR_SCREEN = "\033[H\033[2J"

# Global KWS Parameters
SAMPLE_RATE = 16000
DURATION = 2.0
N_SAMPLES = int(SAMPLE_RATE * DURATION) # 32000
BLOCK_SIZE = 8000  # 0.5s chunks
SLIDING_STEP = 0.5 # Stride
DETECTION_THRESHOLD = 0.65
MARGIN_THRESHOLD = 0.30

def check_dependencies():
    """Verify that needed packages are present and guide the user if not."""
    missing = []
    
    # Try importing numpy
    try:
        import numpy
    except ImportError:
        missing.append("numpy")
        
    # Try importing sounddevice for local mode
    try:
        import sounddevice
    except ImportError:
        missing.append("sounddevice")
        
    # Try importing soundfile for audio writing/reading
    try:
        import soundfile
    except ImportError:
        missing.append("soundfile")

    # Try importing serial for serial mode
    try:
        import serial
    except ImportError:
        missing.append("pyserial")

    if missing:
        print(f"{RED}{BOLD}Missing Python Packages detected!{RESET}")
        print("Please install them by running the following command:")
        print(f"{CYAN}pip install " + " ".join(missing) + f"{RESET}\n")
        
def parse_arguments():
    parser = argparse.ArgumentParser(description="KWS Live Testing Panel")
    parser.add_argument(
        "--mode", 
        choices=["local", "serial"], 
        default="local",
        help="local: Use PC Mic and local models. serial: Read live status from microcontroller."
    )
    parser.add_argument(
        "--port", 
        type=str, 
        default=None,
        help="COM port of the MCU (e.g., COM5, /dev/ttyACM0). Auto-detects if omitted."
    )
    parser.add_argument(
        "--baud", 
        type=int, 
        default=115200,
        help="Baud rate for serial connection (default: 115200)."
    )
    parser.add_argument(
        "--model", 
        choices=["pytorch", "tflite"], 
        default="pytorch",
        help="Model engine to use for local mode (default: pytorch)."
    )
    return parser.parse_args()

# ==============================================================================
# SERIAL MONITOR ENGINE
# ==============================================================================
def run_serial_mode(port_name, baud_rate):
    """Connects to the MCU over Serial and decodes the array outputs."""
    try:
        import serial
        import serial.tools.list_ports
    except ImportError:
        print(f"{RED}Error: pyserial library not found. Run 'pip install pyserial' first.{RESET}")
        return

    # Auto-detect port if none provided
    if port_name is None:
        ports = list(serial.tools.list_ports.comports())
        mcu_ports = []
        for p in ports:
            # Look for typical MCU descriptions (Seeed, Arduino, USB Serial, nRF)
            desc_lower = p.description.lower()
            hw_lower = p.hwid.lower()
            if any(k in desc_lower or k in hw_lower for k in ["seeed", "nrf", "arduino", "usb", "ch340", "cp210", "ftdi"]):
                mcu_ports.append(p.device)
                
        if len(mcu_ports) > 0:
            port_name = mcu_ports[0]
            print(f"{GREEN}Auto-detected Microcontroller on port: {BOLD}{port_name}{RESET}")
        elif len(ports) > 0:
            port_name = ports[0].device
            print(f"{YELLOW}No verified MCU description found. Selecting first COM port: {BOLD}{port_name}{RESET}")
        else:
            print(f"{RED}Error: No COM ports found! Is the microcontroller connected?{RESET}")
            return

    print(f"{CYAN}Connecting to {port_name} at {baud_rate} baud...{RESET}")
    try:
        ser = serial.Serial(port_name, baud_rate, timeout=1.0)
        time.sleep(1.5) # Allow MCU to reset upon connection
        ser.reset_input_buffer()
        print(f"{GREEN}Connected! Watching serial stream...{RESET}\n")
    except Exception as e:
        print(f"{RED}Error opening serial port {port_name}: {e}{RESET}")
        print("Ensure the port is not open in Arduino IDE Serial Monitor.")
        return

    print(CLEAR_SCREEN)
    print("=" * 65)
    print(f"       {MAGENTA}{BOLD}KWS EYEWEAR PRO - MICROCONTROLLER REAL-TIME STREAM{RESET}")
    print("=" * 65)
    print(f"Status: {GREEN}LISTENING ON COM PORT...{RESET}")
    print(f"Format mappings: [1 0 0 ] = Keyword, [0 1 0 ] = Mute, [0 0 1 ] = Unknown")
    print("-" * 65)

    last_detection_time = 0
    
    try:
        while True:
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if not line:
                    continue
                
                # Check for model logs/raw outputs
                if line.startswith("[") and line.endswith("]"):
                    # Process prediction arrays
                    clean_line = line.replace("[", "").replace("]", "").strip()
                    parts = clean_line.split()
                    
                    if len(parts) >= 3:
                        try:
                            # Map parts: target is arumugaraj, silence/mute, unknown
                            # Serial outputs are: [1 0 0] = Target, [0 1 0] = Silence, [0 0 1] = Unknown
                            c_keyword = int(parts[0])
                            c_silence = int(parts[1])
                            c_unknown = int(parts[2])
                            
                            t_stamp = time.strftime('%H:%M:%S')
                            
                            if c_keyword == 1:
                                last_detection_time = time.time()
                                print(f"{RED}{BOLD}[{t_stamp}] ★ KEYWORD SPOTTED ★  -> [ arumugaraj ] detected on-device!{RESET}")
                            elif c_silence == 1:
                                # Only print silence updates occasionally to prevent spam, or print simple status
                                print(f"{BLUE}[{t_stamp}] [Mute / Silence]       -> Environment quiet / background noise.{RESET}")
                            elif c_unknown == 1:
                                print(f"{YELLOW}[{t_stamp}] [Unknown Speech]      -> Non-keyword conversation ignored.{RESET}")
                        except ValueError:
                            print(f"{WHITE}[RAW SERIAL] {line}{RESET}")
                    else:
                        print(f"{WHITE}[RAW SERIAL] {line}{RESET}")
                else:
                    # Print regular serial debug logs
                    print(f"{CYAN}[MCU DEBUG] {line}{RESET}")
            else:
                time.sleep(0.01)
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Serial monitor terminated by user.{RESET}")
        ser.close()

# ==============================================================================
# LOCAL COMPUTER MIC INFERENCE ENGINE (FALLBACK/PC DEMO)
# ==============================================================================
class LocalInferenceEngine:
    def __init__(self, engine_type):
        self.engine_type = engine_type
        self.model = None
        self.device = None
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        
        # Load local extractor parameters matching ui.py
        import torch
        import torchaudio
        
        self.torch = torch
        self.torchaudio = torchaudio
        
        self.mfcc_extractor = torchaudio.transforms.MFCC(
            sample_rate=SAMPLE_RATE,
            n_mfcc=40,
            melkwargs={
                "n_fft": 512,
                "hop_length": 320,
                "win_length": 400,
                "n_mels": 40
            }
        )

    def load_model(self):
        if self.engine_type == "pytorch":
            model_path = "kws_edge_best.pth"
            if not os.path.exists(model_path):
                # Try fallback names
                model_path = "kws_edge.pth"
            
            if not os.path.exists(model_path):
                print(f"{RED}Error: Local PyTorch model weights missing ({model_path}). Run training first!{RESET}")
                return False

            print(f"{CYAN}Loading PyTorch weights: {BOLD}{model_path}{RESET}")
            
            # Need to define structure dynamically matching ui.py
            # Since ui.py is in the workspace, we can import KWSModel directly if we add path
            sys.path.append(os.path.dirname(os.path.abspath(__file__)))
            try:
                from ui import KWSModel
                self.device = self.torch.device('cuda' if self.torch.cuda.is_available() else 'cpu')
                self.model = KWSModel().to(self.device)
                self.model.load_state_dict(self.torch.load(model_path, map_location=self.device))
                self.model.eval()
                print(f"{GREEN}PyTorch Model loaded successfully! ({self.device}){RESET}")
                return True
            except Exception as e:
                print(f"{RED}Failed to dynamically load PyTorch model structure from ui.py: {e}{RESET}")
                return False

        elif self.engine_type == "tflite":
            tflite_path = "kws_edge_best.tflite"
            if not os.path.exists(tflite_path):
                tflite_path = "kws_edge.tflite"
                
            if not os.path.exists(tflite_path):
                print(f"{RED}Error: Local TFLite file missing ({tflite_path}). Run training first!{RESET}")
                return False
                
            print(f"{CYAN}Loading quantized INT8 TFLite model: {BOLD}{tflite_path}{RESET}")
            try:
                import tensorflow as tf
                self.interpreter = tf.lite.Interpreter(model_path=tflite_path)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print(f"{GREEN}Quantized TFLite Interpreter ready!{RESET}")
                return True
            except ImportError:
                print(f"{RED}Error: TensorFlow library missing. Run 'pip install tensorflow' for TFLite mode.{RESET}")
                return False
            except Exception as e:
                print(f"{RED}Failed loading TFLite interpreter: {e}{RESET}")
                return False

    def extract_features(self, wav_numpy):
        # Convert to torch tensor
        wav = self.torch.tensor(wav_numpy, dtype=self.torch.float32)
        # Match standard torchaudio MFCC features
        mfcc = self.mfcc_extractor(wav)
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        return mfcc.T

    def predict(self, wav_numpy):
        mfcc = self.extract_features(wav_numpy)
        
        if self.engine_type == "pytorch":
            mfcc_tensor = mfcc.unsqueeze(0).to(self.device)
            with self.torch.no_grad():
                logits = self.model(mfcc_tensor)
                probs = self.torch.softmax(logits, dim=1)[0].cpu().numpy()
            return probs
            
        elif self.engine_type == "tflite":
            # Reshape input tensor if dynamic
            import numpy as np
            mfcc_np = mfcc.numpy().astype(np.float32)
            mfcc_input = np.expand_dims(mfcc_np, axis=0) # Shape [1, 101, 40]
            
            # Check if input tensor expects INT8
            if self.input_details[0]['dtype'] == np.int8:
                scale, zero_point = self.input_details[0]['quantization']
                mfcc_input = np.round(mfcc_input / scale) + zero_point
                mfcc_input = np.clip(mfcc_input, -128, 127).astype(np.int8)
                
            self.interpreter.set_tensor(self.input_details[0]['index'], mfcc_input)
            self.interpreter.invoke()
            
            output_data = self.interpreter.get_tensor(self.output_details[0]['index'])[0]
            
            # Dequantize output if INT8
            if self.output_details[0]['dtype'] == np.int8:
                scale, zero_point = self.output_details[0]['quantization']
                output_data = (output_data.astype(np.float32) - zero_point) * scale
                
            # Compute Softmax manually over logits
            exp_logits = np.exp(output_data - np.max(output_data))
            probs = exp_logits / np.sum(exp_logits)
            return probs

# Mic capture ring buffer
audio_ring = collections.deque(maxlen=N_SAMPLES)
audio_ring_lock = threading.Lock()

def local_audio_callback(indata, frames, time_info, status):
    import numpy as np
    chunk = indata[:, 0].astype(np.float32)
    with audio_ring_lock:
        audio_ring.extend(chunk)

def run_local_mode(model_type):
    """Captures PC microphone audio and runs local KWS inference."""
    try:
        import sounddevice as sd
        import numpy as np
    except ImportError:
        print(f"{RED}Error: sounddevice and numpy required for local mode.{RESET}")
        return

    # Initialize model loader
    engine = LocalInferenceEngine(model_type)
    if not engine.load_model():
        return

    # Check microphone availability
    try:
        devices = sd.query_devices()
        default_in = sd.default.device[0]
        if default_in < 0 or default_in >= len(devices):
            raise Exception("No default input hardware")
        print(f"{GREEN}Active PC Microphone: {BOLD}{devices[default_in]['name']}{RESET}")
    except Exception as e:
        print(f"{RED}Error initializing microphone hardware: {e}{RESET}")
        return

    # Start sounddevice input stream
    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=1,
        callback=local_audio_callback
    )
    
    print(CLEAR_SCREEN)
    print("=" * 65)
    print(f"       {GREEN}{BOLD}KWS EYEWEAR PRO - LOCAL PC MICROPHONE LIVE TESTING{RESET}")
    print("=" * 65)
    print(f"Engine: {CYAN}{model_type.upper()}{RESET} | Keyword target: {YELLOW}arumugaraj{RESET}")
    print(f"Status: {GREEN}LISTENING REAL-TIME... (Say 'arumugaraj'){RESET}")
    print("-" * 65)

    stream.start()
    consecutive_count = 0
    
    try:
        while True:
            # Wait until buffer is full
            with audio_ring_lock:
                buffer_ready = len(audio_ring) >= N_SAMPLES
                if buffer_ready:
                    audio_segment = np.array(audio_ring)
                else:
                    audio_segment = None
            
            if audio_segment is None:
                time.sleep(0.1)
                continue
                
            # Run local inference
            probs = engine.predict(audio_segment)
            
            # Extract probability values
            mute_prob = probs[0]
            unknown_prob = probs[1]
            kw_prob = probs[2]
            
            # Check thresholds (margins)
            margin = kw_prob - max(mute_prob, unknown_prob)
            
            # Print elegant ASCII meters
            bar_len = 15
            kw_bar = "█" * int(kw_prob * bar_len) + " " * (bar_len - int(kw_prob * bar_len))
            mute_bar = "█" * int(mute_prob * bar_len) + " " * (bar_len - int(mute_prob * bar_len))
            unk_bar = "█" * int(unknown_prob * bar_len) + " " * (bar_len - int(unknown_prob * bar_len))
            
            t_stamp = time.strftime('%H:%M:%S')
            
            sys.stdout.write(f"\r[{t_stamp}] KW: [{RED}{kw_bar}{RESET}] {kw_prob:.2f} | Noise: [{BLUE}{mute_bar}{RESET}] {mute_prob:.2f} | Other: [{YELLOW}{unk_bar}{RESET}] {unknown_prob:.2f}")
            sys.stdout.flush()
            
            # Trigger clean event if spotted
            if kw_prob > DETECTION_THRESHOLD and margin > MARGIN_THRESHOLD:
                consecutive_count += 1
            else:
                consecutive_count = 0
                
            if consecutive_count >= 2: # Require 2 consecutive frames to trigger to reduce false alarms
                print(f"\n{RED}{BOLD}★ DETECTED: [ arumugaraj ] spotted! (Confidence: {kw_prob*100:.1f}%) ★{RESET}\n")
                consecutive_count = 0
                # Debounce: skip slightly to avoid multiple hits
                time.sleep(1.0)
                
            time.sleep(SLIDING_STEP)
            
    except KeyboardInterrupt:
        print(f"\n{YELLOW}Local testing terminated by user.{RESET}")
        stream.stop()
        stream.close()

# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================
if __name__ == "__main__":
    check_dependencies()
    args = parse_arguments()
    
    if args.mode == "serial":
        run_serial_mode(args.port, args.baud)
    else:
        run_local_mode(args.model)
