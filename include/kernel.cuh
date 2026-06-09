#pragma once

#include <iostream>
#include <vector>
#include <cmath>
#include <sndfile.h>
#include <cuda_runtime.h>
#include <cufft.h>
#include <samplerate.h>

// Kernel launch wrappers

void launch_cutoff_kernel(
    cufftComplex* data,
    int n,
    float sampleRate,
    float cutoffHzMin,
    float cutoffHzMax
);

void launch_convolve_kernel(
    cufftComplex* a,
    cufftComplex* b,
    cufftComplex* out,
    int n
);

void launch_pitchshift_kernel(
    cufftComplex* in,
    cufftComplex* out,
    int n,
    float ratio
);

void launch_normalize_kernel(
    cufftComplex* data,
    int n
);