#include "kernel.cuh"
#include "helpers.h"
#include <nvtx3/nvtx3.hpp>

// Optimizaions TODO
/*
Perhaps fuse kernel if we dont use them separately
force float4 operation (pack or just pad)
*/

int main(int argc, char** argv)
{
    const bool cutoff = argc == 8;
    if (argc != 6 && !cutoff)
    {
        std::cerr << "Usage: " << argv[0] << " input.wav output.wav ir.wav decay_seconds pitch_ratio [cutoffMin] [cutoffMax]\n";
        return 1;
    }

    const char* inPath    = argv[1];
    const char* outPath   = argv[2];
    const char* irInPath  = argv[3];
    const float decaySeconds = std::atof(argv[4]);
    const float ratio    = std::atof(argv[5]);

    const float cutoffMin = cutoff ? std::atof(argv[6]) : 0;
    const float cutoffMax = cutoff ? std::atof(argv[7]) : 0;

    int channels, sampleRate;
    sf_count_t totalFrames, totalSamples;

    auto interleaved = loadWav(inPath, channels, sampleRate, totalFrames, totalSamples);
    if(interleaved.size() == 0) return 1;

    int irChannels, irSampleRate;
    sf_count_t irTotalFrames, irTotalSamples;

    auto irInterleaved = loadWav(irInPath, irChannels, irSampleRate, irTotalFrames, irTotalSamples);
    if(irInterleaved.size() == 0) return 1;

    // De-interleave into per-channel buffers
    std::vector<std::vector<float>> channelData(channels, std::vector<float>(totalFrames));
    for (sf_count_t f = 0; f < totalFrames; ++f)
        for (int c = 0; c < channels; ++c)
            channelData[c][f] = interleaved[f * channels + c];

    std::vector<std::vector<float>> irChannelData(irChannels, std::vector<float>(irTotalFrames));
    for (sf_count_t f = 0; f < irTotalFrames; ++f)
        for (int c = 0; c < irChannels; ++c)
            irChannelData[c][f] = irInterleaved[f * irChannels + c];

    // resample IR into input sample rate
    if (irSampleRate != sampleRate)
    {
        std::cout << "Resampling IR from " << irSampleRate << " to " << sampleRate << " Hz\n";
        for (int c = 0; c < irChannels; ++c)
            irChannelData[c] = resampleIR(irChannelData[c], irSampleRate, sampleRate);
        
        // update irTotalFrames to match new length
        irTotalFrames = irChannelData[0].size();
    }

    // find peak sample in IR
    float irEnergy = 0.0f;
    for (int i = 0; i < (int)irChannelData[0].size(); ++i)
        irEnergy += irChannelData[0][i] * irChannelData[0][i];
    irEnergy = sqrtf(irEnergy);

    // normalize IR
    if (irEnergy > 0.0f)
        for (int c = 0; c < irChannels; ++c)
            for (int i = 0; i < (int)irChannelData[c].size(); ++i)
                irChannelData[c][i] /= irEnergy;

    // find IR peak amplitude (with idx)
    int peakIdx = 0;
    float peakVal = 0.0f;
    for (int i = 0; i < (int)irChannelData[0].size(); ++i)
    {
        float v = std::abs(irChannelData[0][i]);
        if (v > peakVal) { peakVal = v; peakIdx = i; }
    }

    // apply exp decay relative to the peak of IR
    for (int c = 0; c < irChannels; ++c)
        for (int i = 0; i < (int)irChannelData[c].size(); ++i)
        {
            float t = (float)(i - peakIdx) / sampleRate;  // relative to peak
            float env = i < peakIdx ? 0.0f : expf(-6.0f * t / decaySeconds);
            irChannelData[c][i] *= env;
        }

    // resize buffers
    int maxIrSamples = (int)(sampleRate * decaySeconds);
    for (int c = 0; c < irChannels; ++c)
        if ((int)irChannelData[c].size() > maxIrSamples)
            irChannelData[c].resize(maxIrSamples);
    irTotalFrames = irChannelData[0].size();

    int n = nextPow2(totalFrames + irTotalFrames - 1);

    // Create 1D FFT plan
    cufftHandle plan;
    if (cufftPlan1d(&plan, n, CUFFT_C2C, 1) != CUFFT_SUCCESS)
    {
        std::cerr << "cufftPlan1d failed\n";
        return 1;
    }

    // Allocate IR buffer
    std::vector<cufftComplex> h_ir(n, {0.0f, 0.0f});
    for (int i = 0; i < irTotalFrames; ++i)
        h_ir[i].x = irChannelData[0][i];

    // allocate device buffers
    cufftComplex* d_data = nullptr;
    cudaMalloc(&d_data, sizeof(cufftComplex) * n);

    cufftComplex* d_ir = nullptr;
    cudaMalloc(&d_ir, sizeof(cufftComplex) * n);

    cufftComplex* d_pitched = nullptr;
    cudaMalloc(&d_pitched, sizeof(cufftComplex) * n);

    sf_count_t outputFrames = totalFrames + irTotalFrames - 1;
    std::vector<float> outputInterleaved(outputFrames * channels);

    // for each channel
    for (int c = 0; c < channels; ++c)
    {
        nvtxRangePush("Channel effects");
        std::fill(h_ir.begin(), h_ir.end(), cufftComplex{0.0f, 0.0f});
        int irCh = (c < irChannels) ? c : 0;
        for (int i = 0; i < irTotalFrames; ++i)
            h_ir[i].x = irChannelData[irCh][i];

        cudaMemcpy(d_ir, h_ir.data(), sizeof(cufftComplex) * n, cudaMemcpyHostToDevice);
        nvtxRangePush("FFT IR");
        cufftExecC2C(plan, d_ir, d_ir, CUFFT_FORWARD);
        nvtxRangePop();

        // Pack real samples into complex (imaginary = 0)
        std::vector<cufftComplex> h_data(n, {0.0f, 0.0f});
        for (int i = 0; i < totalFrames; ++i)
        {
            h_data[i].x = channelData[c][i];
            h_data[i].y = 0.0f;
        }

        cudaMemcpy(d_data, h_data.data(), sizeof(cufftComplex) * n, cudaMemcpyHostToDevice);

        // Forward FFT
        nvtxRangePush("FFT Channel");
        cufftExecC2C(plan, d_data, d_data, CUFFT_FORWARD);
        nvtxRangePop();

        nvtxRangePush("Effects");
        if(cutoff) {
            launch_cutoff_kernel(d_data, n, sampleRate, cutoffMin, cutoffMax);
        }

        launch_pitchshift_kernel(d_data, d_pitched, n, ratio);

	    launch_convolve_kernel(d_pitched, d_ir, d_data, n);
        nvtxRangePop();

        cudaDeviceSynchronize();

        // Inverse FFT
        nvtxRangePush("IFFT");
        cufftExecC2C(plan, d_data, d_data, CUFFT_INVERSE);
        nvtxRangePop();

        // Normalize
        launch_normalize_kernel(d_data, n);
        cudaDeviceSynchronize();

        cudaMemcpy(h_data.data(), d_data, sizeof(cufftComplex) * n, cudaMemcpyDeviceToHost);

        // Re-interleave
        for (int i = 0; i < outputFrames; ++i)
            outputInterleaved[i * channels + c] = h_data[i].x;
        nvtxRangePop();
    }

    // find peak
    float peak = 0.0f;
    for (float s : outputInterleaved)
        peak = std::max(peak, std::abs(s));

    // scale down to just below 1.0
    if (peak > 0.0f)
    {
        float scale = 0.99f / peak;
        for (float& s : outputInterleaved)
            s *= scale;
    }

    // write output
    SF_INFO outInfo{};
    outInfo.samplerate = sampleRate;
    outInfo.channels   = channels;
    outInfo.format     = SF_FORMAT_WAV | SF_FORMAT_PCM_16;

    SNDFILE* outFile = sf_open(outPath, SFM_WRITE, &outInfo);
    if (!outFile)
    {
        std::cerr << "Failed to open output: " << sf_strerror(nullptr) << "\n";
        return 1;
    }
    sf_writef_float(outFile, outputInterleaved.data(), outputFrames);
    sf_close(outFile);

    // cleanup cuda objects
    cufftDestroy(plan);
    cudaFree(d_data);
    cudaFree(d_ir);
    cudaFree(d_pitched);

    return 0;
}
