#pragma once

#include <vector>
#include <sndfile.h>

std::vector<float> resampleIR(const std::vector<float>& input, int srcRate, int dstRate);
int nextPow2(int n);
std::vector<float> loadWav(const char* inPath, int& channels, int& sampleRate, sf_count_t& totalFrames, sf_count_t& totalSamples);