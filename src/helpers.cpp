#include "helpers.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <cufft.h>
#include <samplerate.h>

std::vector<float> resampleIR(const std::vector<float>& input, int srcRate, int dstRate)
{
    double ratio = (double)dstRate / (double)srcRate;
    int outputFrames = (int)(input.size() * ratio) + 1;
    std::vector<float> output(outputFrames);

    SRC_DATA data;
    data.data_in       = input.data();
    data.data_out      = output.data();
    data.input_frames  = input.size();
    data.output_frames = outputFrames;
    data.src_ratio     = ratio;

    src_simple(&data, SRC_SINC_BEST_QUALITY, 1);  // 1 = mono

    output.resize(data.output_frames_gen);
    return output;
}

int nextPow2(int n)
{
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}

std::vector<float> loadWav(const char* inPath, int& channels, int& sampleRate, sf_count_t& totalFrames, sf_count_t& totalSamples) {
    SF_INFO sfInfo{};
    SNDFILE* inFile = sf_open(inPath, SFM_READ, &sfInfo);
    if (!inFile)
    {
        std::cerr << "Failed to open input: " << sf_strerror(nullptr) << "\n";
        return {};
    }

    channels     = sfInfo.channels;
    sampleRate   = sfInfo.samplerate;
    totalFrames  = sfInfo.frames;
    totalSamples = totalFrames * channels;

    std::vector<float> interleaved(totalSamples);
    sf_readf_float(inFile, interleaved.data(), totalFrames);
    sf_close(inFile);

    std::cout << "Loaded " << inPath << ": " << totalFrames << " frames, "
              << channels << "ch, " << sampleRate << " Hz\n";
    
    return interleaved;
}