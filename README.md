# Audio manipulation in CUDA with cuFFT

A GPU-accelerated audio processing pipeline that applies convolution reverb, pitch shifting, and frequency filtering to WAV files using CUDA and cuFFT.
 
## Features
 
- **Convolution Reverb** — convolves an input audio file with an impulse response (IR) using FFT-based overlap-add, with configurable exponential decay
- **Pitch Shifting** — shifts pitch by resampling FFT bins with linear interpolation between adjacent bins
- **Frequency Cutoff Filter** — zeroes out FFT bins outside a specified frequency band (bandpass filter)
- **IR Resampling** — automatically resamples the impulse response to match the input sample rate using libsamplerate (SRC_SINC_BEST_QUALITY)
- **Multi-channel support** — processes each audio channel independently, mapping IR channels where available


## Dependencies
 
- [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit) (cuFFT)
- [libsndfile](https://libsndfile.github.io/libsndfile/) — WAV I/O
- [libsamplerate](https://libsndfile.github.io/libsamplerate/) — IR resampling
- [NVTX3](https://github.com/NVIDIA/NVTX) — profiling markers (optional, for Nsight, usually included with CUDA Toolkit)


## Usage
 
```
./audio_fx input.wav output.wav ir.wav decay_seconds pitch_ratio [cutoffMin cutoffMax]
```
 
| Argument | Description |
|---|---|
| `input.wav` | Input audio file |
| `output.wav` | Output audio file |
| `ir.wav` | Impulse response WAV for convolution reverb |
| `decay_seconds` | Exponential decay duration applied to the IR |
| `pitch_ratio` | Pitch shift ratio. Use powers of 2 (e.g. `1.0` = no shift, `2.0` = one octave up, `0.5` = one octave down). Non-power-of-2 values will produce inharmonic artifacts since the implementation works by directly shifting FFT bins |
| `cutoffMin` | *(optional)* Low cutoff frequency in Hz |
| `cutoffMax` | *(optional)* High cutoff frequency in Hz |
 
> `cutoffMin` and `cutoffMax` must both be provided together to enable the bandpass filter.
 
### Examples
 
Apply reverb with a 2-second decay, no pitch shift:
```
./audio_fx dry.wav wet.wav room.wav 2.0 1.0
```
 
Pitch up by a fifth (~2×), with reverb and a bandpass filter between 200–8000 Hz:
```
./audio_fx dry.wav wet.wav room.wav 1.5 2 200 8000
```

## Processing Pipeline
 
For each audio channel:
 
1. IR is loaded, normalized (L2 energy), and an exponential decay envelope is applied relative to the IR peak
2. Input and IR are zero-padded to the next power of two: `n = nextPow2(inputFrames + irFrames - 1)`
3. Both signals are forward-FFT'd via `cufftExecC2C`
4. *(optional)* Bandpass filter applied in frequency domain
5. Pitch shift applied by bin remapping with interpolation
6. Convolution via complex multiply in frequency domain
7. Inverse FFT, then normalized
8. Output is peak-normalized to 0.99 before writing
## Potential Optimizations
 
- Fuse kernels that are not used independently to reduce kernel launch overhead
- Force `float4` packing/padding across all kernels (currently only `convolve_kernel` uses `float4`)
