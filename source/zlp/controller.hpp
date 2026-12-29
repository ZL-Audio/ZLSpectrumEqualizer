// Copyright (C) 2026 - zsliu98
// This file is part of ZLSpectrumEqualizer
//
// ZLSpectrumEqualizer is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License Version 3 as published by the Free Software Foundation.
//
// ZLSpectrumEqualizer is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License along with ZLSpectrumEqualizer. If not, see <https://www.gnu.org/licenses/>.

#pragma once

#include <bitset>
#include <limits>
#include <mutex>
#include <span>
#include <juce_audio_processors/juce_audio_processors.h>

#include "zlp_definitions.hpp"
#include "../dsp/filter/ideal_filter/ideal.hpp"
#include "../dsp/filter/empty_filter/empty.hpp"
#include "../dsp/filter/spec_dynamic/spec_response.hpp"
#include "../dsp/filter/spec_dynamic/spec_follower.hpp"
#include "../dsp/filter/spec_dynamic/spec_dynamic.hpp"
#include "../dsp/filter/spec_dynamic/spec_smoother.hpp"
#include "../dsp/filter/spec_dynamic/spec_tilter.hpp"
#include "../dsp/fft/zldsp_fft_include.hpp"
#include "../dsp/loudness/lufs_matcher.hpp"
#include "../dsp/gain/gain.hpp"

#include "../dsp/filter/iir_filter/tdf/tdf.hpp"
#include "../dsp/splitter/inplace_ms_splitter.hpp"

#include "../chore/thread/notifier.hpp"
#include "../chore/thread/tri_buffer.hpp"

#include "../dsp/analyzer/analyzer_base/analyzer_sender_base.hpp"

namespace zlp {
    namespace hn = hwy::HWY_NAMESPACE;

    template <typename T, std::size_t N, typename... Args, std::size_t... I>
    constexpr std::array<T, N> make_array_of_impl(std::index_sequence<I...>, Args&&... args) {
        return {{(static_cast<void>(I), T(std::forward<Args>(args)...))...}};
    }

    template <typename T, std::size_t N, typename... Args>
    constexpr std::array<T, N> make_array_of(Args&&... args) {
        return make_array_of_impl<T, N>(std::make_index_sequence<N>{}, std::forward<Args>(args)...);
    }

    class Controller final : private juce::AsyncUpdater {
        static_assert(
            ZL_ENABLE_FILTER_SCALED_PASS != 0, "zlp::Controller requires ZL_ENABLE_FILTER_SCALED_PASS to be enabled.");

    public:
        static constexpr size_t kFilterSize = 16;

        explicit Controller(juce::AudioProcessor& p);

        ~Controller() override;

        void prepare(double sample_rate, size_t max_num_samples);

        [[nodiscard]] bool isPrepared() const noexcept {
            return prepared_.load(std::memory_order::seq_cst);
        }

        void preparePendingFFTForStoppedRestore();

        /**
         * apply pending parameter and routing changes before processing a host block
         * @param main_mono whether the main input is mono
         * @param side_mono whether the selected sidechain input is mono
         * @param external_side whether the sidechain uses the auxiliary bus
         */
        void prepareBuffer(bool main_mono, bool side_mono, bool external_side);

        void process(const std::array<float*, 4>& buffer, size_t num_samples, bool is_bypass);

        void setFilterStatus(const size_t idx, const FilterStatus filter_status) {
            const auto previous = a_filter_status_[idx].exchange(filter_status, std::memory_order::relaxed);
            if (previous == FilterStatus::kOff && filter_status != FilterStatus::kOff) {
                to_reset_band_[idx].signal();
            }
            to_update_filter_status_.signal();
            to_update_.signal();
        }

        void setFilterType(const size_t idx, const zldsp::filter::FilterType type) {
            emptys_[idx].setFilterType(type);
            to_update_dynamic_status_.signal();
            to_update_empty_bases_[idx].signal();
            to_update_spec_response_.signal();
            to_update_.signal();
        }

        void setPassScaleON(const size_t idx, const bool pass_scale_on) {
            pass_scale_on_[idx].store(pass_scale_on, std::memory_order::relaxed);
            to_update_empty_bases_[idx].signal();
            to_update_spec_response_.signal();
            to_update_.signal();
        }

        /**
         * set the magnitude scale of a band's scaled low/high-pass filter
         * @param idx the band index
         * @param scale a finite magnitude scale in [0, 1]
         */
        void setScale(const size_t idx, const double scale) {
            scales_[idx].store(scale, std::memory_order::relaxed);
            to_update_empty_bases_[idx].signal();
            to_update_spec_response_.signal();
            to_update_.signal();
        }

        void setLRMS(const size_t idx, const FilterStereo filter_stereo) {
            a_lrms_[idx].store(filter_stereo, std::memory_order::relaxed);
            to_update_lrms_.signal();
            to_update_.signal();
        }

        auto& getAnalyzerSender() {
            return analyzer_sender_;
        }

        void setLoudnessMatchON(const bool f) {
            if (f == getLoudnessMatchON()) {
                return;
            }
            loudness_match_state_.store(f ? LoudnessMatchState::kStarting : LoudnessMatchState::kOff,
                                        std::memory_order::relaxed);
            to_update_.signal();
        }

        bool getLoudnessMatchON() const {
            return loudness_match_state_.load(std::memory_order::relaxed) != LoudnessMatchState::kOff;
        }

        double getLUFSMatcherDiff() const {
            if (loudness_match_state_.load(std::memory_order_acquire) != LoudnessMatchState::kOn) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            return loudness_matcher_.getDiff();
        }

        void setTargetGain(const size_t band, const float gain) {
            empty_target_gains_[band].store(gain, std::memory_order::relaxed);
            to_update_empty_targets_[band].signal();
            to_update_spec_response_.signal();
            to_update_.signal();
        }

        void setSpecSmoothValue(const float smooth) {
            a_spec_smooth_value_.store(smooth, std::memory_order::relaxed);
            to_update_spec_smooth_.signal();
            to_update_.signal();
        }

        void setSpecSmoothType(const zldsp::filter::SpecSmoother<float>::SmoothMethod method) {
            a_spec_smooth_type_.store(method, std::memory_order::relaxed);
            to_update_spec_smooth_.signal();
            to_update_.signal();
        }

        void setSpecTiltSlope(const float slope) {
            a_spec_tilt_slope_.store(slope, std::memory_order::relaxed);
            to_update_spec_tilt_.signal();
            to_update_.signal();
        }

        void setSpecGate(const float gate) {
            a_spec_gate_.store(gate, std::memory_order::relaxed);
            to_update_spec_gate_.signal();
            to_update_.signal();
        }

        void setOutputGain(const float gain) {
            a_output_gain_.store(gain, std::memory_order::relaxed);
            to_update_output_gain_.signal();
            to_update_.signal();
        }

        void setOutputStereo(const FilterStereo stereo) {
            a_output_stereo_.store(stereo, std::memory_order::relaxed);
            to_update_.signal();
        }

        void setSpecAttack(const size_t idx, const float attack) {
            a_spec_attack_[idx].store(attack, std::memory_order::relaxed);
            to_update_spec_attack_[idx].signal();
            to_update_.signal();
        }

        void setSpecRelease(const size_t idx, const float release) {
            a_spec_release_[idx].store(release, std::memory_order::relaxed);
            to_update_spec_release_[idx].signal();
            to_update_.signal();
        }

        void setSpecFollowerSkewAttack(const float skew) {
            a_spec_skew_attack_.store(skew, std::memory_order::relaxed);
            to_update_spec_follower_curves_.signal();
            to_update_.signal();
        }

        void setSpecFollowerSkewRelease(const float skew) {
            a_spec_skew_release_.store(skew, std::memory_order::relaxed);
            to_update_spec_follower_curves_.signal();
            to_update_.signal();
        }

        void setFFTResolution(const FFTResolution resolution) {
            const auto slot = static_cast<size_t>(resolution);
            if (slot >= kNumFFTResolutions) {
                return;
            }
            // order the request and the ready check against the engine reset in prepare()
            a_fft_resolution_.store(resolution, std::memory_order::seq_cst);
            if (isPrepared() && ready_fft_engines_[slot].load(std::memory_order::seq_cst) == nullptr) {
                triggerAsyncUpdate();
            }
            to_update_.signal();
        }

        void setDynamicON(const size_t idx, const bool dynamic_on) {
            a_dynamic_on_[idx].store(dynamic_on, std::memory_order::relaxed);
            to_update_dynamic_status_.signal();
            to_update_.signal();
        }

        void setDynamicBypass(const size_t idx, const bool dynamic_bypass) {
            a_dynamic_bypass_[idx].store(dynamic_bypass, std::memory_order::relaxed);
            to_update_dynamic_status_.signal();
            to_update_.signal();
        }

        void setDynamicDelta(const size_t idx, const bool dynamic_delta) {
            a_dynamic_delta_[idx].store(dynamic_delta, std::memory_order::relaxed);
            to_update_dynamic_status_.signal();
            to_update_.signal();
        }

        void setDynamicMode(const size_t idx, const DynamicMode mode) {
            a_dynamic_mode_[idx].store(mode, std::memory_order::relaxed);
            to_update_dynamic_status_.signal();
            to_update_.signal();
        }

        void setSpecThresholdAbs(const size_t idx, const float threshold) {
            a_spec_threshold_abs_[idx].store(threshold, std::memory_order::relaxed);
            to_update_spec_threshold_[idx].signal();
            to_update_.signal();
        }

        void setSpecThresholdBand(const size_t idx, const float threshold) {
            a_spec_threshold_band_[idx].store(threshold, std::memory_order::relaxed);
            to_update_spec_threshold_[idx].signal();
            to_update_.signal();
        }

        void setSpecThresholdRel(const size_t idx, const float threshold) {
            a_spec_threshold_rel_[idx].store(threshold, std::memory_order::relaxed);
            to_update_spec_threshold_[idx].signal();
            to_update_.signal();
        }

        void setSpecKnee(const size_t idx, const float knee) {
            a_spec_knee_[idx].store(knee, std::memory_order::relaxed);
            to_update_spec_knee_[idx].signal();
            to_update_.signal();
        }

        auto& getEmptyFilters() {
            return emptys_;
        }

        auto& getEmptyUpdateFlags() {
            return to_update_empty_bases_;
        }

        auto& getUpdateFlag() {
            return to_update_;
        }

        auto& getSpecResponseUpdateFlag() {
            return to_update_spec_response_;
        }

        auto& getChannelDataUpdateFlag() {
            return to_update_channel_data_;
        }

        void setSGCON(const bool f) {
            a_sgc_on_.store(f, std::memory_order::relaxed);
            to_update_sgc_on_.signal();
            to_update_.signal();
        }

        double getDisplayedGain() const {
            return displayed_gain_.load(std::memory_order::relaxed);
        }

        void setEditorON(bool editor_on);

        void setSoloWholeIdx(const size_t idx) {
            a_solo_whole_idx_.store(idx, std::memory_order::relaxed);
            to_update_solo_.signal();
            to_update_.signal();
        }

        void setSoloGain(const float gain) {
            a_solo_gain_db_.store(gain, std::memory_order::relaxed);
            to_update_solo_gain_.signal();
            to_update_.signal();
        }

        float getSoloGain() const {
            return a_solo_gain_db_.load(std::memory_order::relaxed);
        }

        void resetSoloGain() {
            a_solo_gain_db_.store(0.f, std::memory_order::relaxed);
            to_reset_solo_gain_.signal();
            to_update_solo_gain_.signal();
            to_update_.signal();
        }

        bool pullDynamicResponse(size_t channel, std::span<float> delta_db);

    private:
        enum class SideStatus {
            kNotRequired, kLR, kMS, kLRMS
        };

        enum class FrameSource { kDryInput, kInverseFFT };

        static constexpr hn::ScalableTag<float> d{};
        static constexpr size_t lanes = hn::MaxLanes(d);

        struct ChannelData {
            std::vector<size_t> bands{};
            zldsp::vector::aligned_vector<float> static_response;

            zldsp::vector::aligned_vector<float> fft_side_abs_sqr;
            zldsp::filter::SpecSmoother<float>::SmoothBounds smooth_bounds;
            size_t side_start_idx{0}, side_end_idx{0};

            size_t dynamic_start_idx{0}, dynamic_end_idx{0};
            std::vector<size_t> dynamic_bands{};
            zldsp::vector::aligned_vector<float> dynamic_response;
            // applyChannelResponses forms the audible delta (H - I) from the selected transfer H.
            zldsp::vector::aligned_vector<float> delta_response;
            bool require_relative{false};
        };

        struct SharedData {
            zldsp::vector::aligned_vector<float> delta;
            size_t dyn_start{0}, dyn_end{0};
        };

        using TriBuffers = std::array<zlchore::thread::TriBuffer<SharedData>, 5>;

        struct FFTEngine {
            FFTEngine(size_t order, double sample_rate);

            void reset();

            zldsp::fft::RFFT<float> fft_;
            const size_t fft_size_ = fft_.get_size();
            const size_t fft_hop_size_ = fft_size_ / 4;
            const size_t num_bin_effective_ = fft_size_ / 2;
            size_t fft_count_{0}, fft_pos_{0};
            zldsp::vector::aligned_vector<float> window1_, window2_, window_bypass_;
            std::array<zldsp::vector::aligned_vector<float>, 4> input_fifos_, fft_ins_;
            std::array<zldsp::vector::aligned_vector<float>, 2> output_fifos_, fft_out_reals_, fft_out_imags_;

            zldsp::vector::aligned_vector<float> ws_, dynamic_band_response_;
            std::vector<double> attack_scaling_, release_scaling_;
            std::array<zldsp::filter::SpecResponse<float>, kBandNum> spec_response_
                = make_array_of<zldsp::filter::SpecResponse<float>, kBandNum>();
            std::array<zldsp::filter::SpecFollower<float>, kBandNum> spec_follower_
                = make_array_of<zldsp::filter::SpecFollower<float>, kBandNum>();
            std::array<zldsp::filter::SpecDynamic<float>, kBandNum> spec_dynamic_
                = make_array_of<zldsp::filter::SpecDynamic<float>, kBandNum>();
            zldsp::filter::SpecSmoother<float> spec_smoother_;
            zldsp::filter::SpecTilter<float> spec_tilter_;

            std::array<ChannelData, 5> channel_datas_{};
            ChannelData& stereo_data_{channel_datas_[0]};
            ChannelData& l_data_{channel_datas_[1]};
            ChannelData& r_data_{channel_datas_[2]};
            ChannelData& m_data_{channel_datas_[3]};
            ChannelData& s_data_{channel_datas_[4]};
            TriBuffers tri_buffers_{};

            void forwardInputPair(size_t first_channel);

            void gatherWindowedInput(size_t chan);

            void analyzeExternalSideChain(SideStatus side_status);

            template <SideStatus channels>
            void analyzeSideChainPair(ChannelData& ch1, ChannelData& ch2);

            void gatherWindowedMidSideInput();

            void computeSideChainPowerFromSpectrum();

            void applyMainResponse(size_t mask, bool is_delta);

            template <size_t channel_mask>
            void applyChannelResponses(bool is_delta);

            template <FrameSource source>
            void overlapAdd();
        };

        juce::AudioProcessor& p_ref_;
        zlchore::thread::Notifier to_update_{false};
        // lazy FFT and analyzer preparation (engines cached until the sample rate changes)
        static constexpr size_t kNumFFTResolutions = static_cast<size_t>(FFTResolution::kExtremeHigh) + 1;
        std::atomic<FFTResolution> a_fft_resolution_{FFTResolution::kMedium};
        std::atomic<bool> prepared_{false};
        double sample_rate_{0.0};
        size_t max_chunk_size_{0};
        std::mutex prepare_mutex_{};
        std::array<std::unique_ptr<FFTEngine>, kNumFFTResolutions> owned_fft_engines_{};
        // lock-free publication pointers read by the audio thread
        std::array<std::atomic<FFTEngine*>, kNumFFTResolutions> ready_fft_engines_{};
        FFTEngine* c_active_fft_{nullptr};
        std::atomic<TriBuffers*> active_tri_buffers_{nullptr};

        enum class LatencyPublishState { kIdle, kPublishing, kPending };
        std::atomic<LatencyPublishState> latency_publish_state_{LatencyPublishState::kIdle};
        std::atomic<int> latency_samples_{0};
        // filter status
        std::array<std::atomic<FilterStatus>, kBandNum> a_filter_status_{};
        std::array<FilterStatus, kBandNum> filter_status_{FilterStatus::kOff};
        zlchore::thread::Notifier to_update_filter_status_{false};
        std::array<zlchore::thread::Notifier, kBandNum> to_reset_band_{};
        std::vector<size_t> on_bands_{};
        // filter l/r/m/s
        std::array<std::atomic<FilterStereo>, kBandNum> a_lrms_{};
        std::array<FilterStereo, kBandNum> lrms_{};
        zlchore::thread::Notifier to_update_lrms_{false};
        // empty filters for holding atomic parameters
        std::array<zldsp::filter::Empty, kBandNum> emptys_{};
        std::array<zlchore::thread::Notifier, kBandNum> to_update_empty_bases_{};
        std::array<std::atomic<bool>, kBandNum> pass_scale_on_{};
        std::array<std::atomic<double>, kBandNum> scales_ = make_array_of<std::atomic<double>, kBandNum>(1.0);
        std::array<std::atomic<float>, kBandNum> empty_target_gains_{};
        std::array<zlchore::thread::Notifier, kBandNum> to_update_empty_targets_{};
        // filter dynamic flags
        std::array<std::atomic<DynamicMode>, kBandNum> a_dynamic_mode_{};
        std::array<DynamicMode, kBandNum> dynamic_mode_{};
        std::array<std::atomic<bool>, kBandNum> a_dynamic_on_{};
        std::array<std::atomic<bool>, kBandNum> a_dynamic_bypass_{};
        std::array<bool, kBandNum> dynamic_on_{};
        std::array<bool, kBandNum> dynamic_bypass_{};
        zlchore::thread::Notifier to_update_dynamic_status_{false};
        bool has_dynamic_bands_{false};

        // filter dynamic parameters
        std::atomic<float> a_spec_smooth_value_{0.0f};
        std::atomic<zldsp::filter::SpecSmoother<float>::SmoothMethod> a_spec_smooth_type_{
            zldsp::filter::SpecSmoother<float>::SmoothMethod::kOCT};
        zlchore::thread::Notifier to_update_spec_smooth_{false};

        std::atomic<float> a_spec_tilt_slope_{0.0f};
        zlchore::thread::Notifier to_update_spec_tilt_{false};

        std::atomic<float> a_spec_gate_{-80.0f};
        zlchore::thread::Notifier to_update_spec_gate_{false};
        float spec_gate_{-80.0f};

        std::array<std::atomic<float>, kBandNum> a_spec_attack_{};
        std::array<zlchore::thread::Notifier, kBandNum> to_update_spec_attack_{};
        std::array<std::atomic<float>, kBandNum> a_spec_release_{};
        std::array<zlchore::thread::Notifier, kBandNum> to_update_spec_release_{};
        std::atomic<float> a_spec_skew_attack_{0.9f};
        std::atomic<float> a_spec_skew_release_{0.2f};
        zlchore::thread::Notifier to_update_spec_follower_curves_{false};
        std::bitset<kBandNum> stale_attack_tables_{}, stale_release_tables_{};

        std::array<std::atomic<float>, kBandNum> a_spec_threshold_abs_{};
        std::array<std::atomic<float>, kBandNum> a_spec_threshold_band_{};
        std::array<std::atomic<float>, kBandNum> a_spec_threshold_rel_{};
        std::array<zlchore::thread::Notifier, kBandNum> to_update_spec_threshold_{};
        std::array<std::atomic<float>, kBandNum> a_spec_knee_{};
        std::array<zlchore::thread::Notifier, kBandNum> to_update_spec_knee_{};

        std::array<std::atomic<bool>, kBandNum> a_dynamic_delta_{false};
        std::array<bool, kBandNum> dynamic_delta_{false};
        bool dynamic_delta_on_{false};

        // filters for calculating prototype response and biquad response
        zldsp::filter::Ideal<float, kFilterSize> ideal_{};
        std::array<bool, kBandNum> to_update_bases_{false};
        zlchore::thread::Notifier to_update_spec_response_{false};

        // spectrum processing
        static constexpr float kUnsetFollowerSkew = std::numeric_limits<float>::infinity();
        float applied_attack_skew_{kUnsetFollowerSkew}, applied_release_skew_{kUnsetFollowerSkew};
        std::array<float, kBandNum> band_avgs_{};

        size_t active_route_mask_{0};
        size_t delta_route_mask_{0};
        std::array<bool, 5> to_update_channel_static_{false};
        std::array<bool, 5> to_update_channel_smooth_bounds_{false};
        zlchore::thread::Notifier to_update_channel_data_{false};

        SideStatus side_status_{SideStatus::kNotRequired};

        bool c_main_mono_{false}, c_side_mono_{false};
        bool is_ext_side_{false};

        static constexpr size_t kAnalyzerStreamNum = 3;
        zldsp::analyzer::AnalyzerSenderBase<float, kAnalyzerStreamNum> analyzer_sender_{};
        std::atomic<bool> analyzer_initialized_{false};
        std::array<std::vector<float>, 2> pre_analyzer_temp_;
        std::array<std::vector<float>, 2> side_analyzer_temp_;
        std::array<float*, 2> pre_analyzer_ptrs_{};
        std::array<float*, 2> post_analyzer_ptrs_{};
        std::array<float*, 2> side_analyzer_ptrs_{};

        // loudness matcher
        enum class LoudnessMatchState { kOff, kStarting, kOn };
        std::atomic<LoudnessMatchState> loudness_match_state_{LoudnessMatchState::kOff};
        bool loudness_matcher_on_{false};
        zldsp::loudness::LUFSMatcher<float> loudness_matcher_{true};

        std::atomic<bool> a_sgc_on_{false};
        zlchore::thread::Notifier to_update_sgc_on_{false};
        bool sgc_on_{false};
        std::array<double, kBandNum> sgc_values_{};
        float sgc_gain_linear_{1.f};
        std::atomic<double> displayed_gain_{1.};

        std::atomic<bool> a_editor_on_{false};
        bool editor_on_{false};

        // output gain
        std::atomic<float> a_output_gain_{0.0f};
        zlchore::thread::Notifier to_update_output_gain_{false};
        float output_gain_linear_{1.f};
        zldsp::gain::Gain<float> output_gain_dsp_{};

        // final output stereo selection
        std::atomic<FilterStereo> a_output_stereo_{FilterStereo::kStereo};
        FilterStereo output_stereo_{FilterStereo::kStereo};

        // solo related
        zldsp::filter::TDF<float, kFilterSize / 2> solo_filter_;
        std::array<std::vector<float>, 2> solo_buffers_{};
        std::array<float*, 2> solo_pointers_{};
        zlchore::thread::Notifier to_update_solo_{false};
        std::atomic<size_t> a_solo_whole_idx_{2 * kBandNum};
        bool c_solo_on_{false};
        size_t c_solo_idx_{0};
        zlchore::thread::Notifier to_reset_solo_gain_{false};
        zlchore::thread::Notifier to_update_solo_gain_{false};
        std::atomic<float> a_solo_gain_db_{0.f};
        zldsp::gain::Gain<float> solo_gain_dsp_{};

        FFTEngine* prepareRequestedFFTLocked();

        void prepareAnalyzerLocked();

        void activateFFT(FFTEngine& engine);

        bool updateLatency(const FFTEngine& engine);

        void publishLatency();

        /** @return whether the detector or analyzer needs external sidechain samples */
        [[nodiscard]] bool capturesExternalSide() const noexcept {
            return is_ext_side_ && (side_status_ != SideStatus::kNotRequired || editor_on_);
        }

        void exchangeFifoSamples(const std::array<float*, 4>& buffer, size_t offset, size_t chunk);

        void processFrame(bool is_bypass);

        void processDynamicBands(ChannelData& data, zlchore::thread::TriBuffer<SharedData>& shared_data);

        void processOutputChunk(const std::array<float*, 4>& buffer, size_t offset, size_t chunk, bool is_bypass);

        void processSoloChunk(size_t chunk, bool is_bypass);

        void updateFilterStatus();

        void updateDynamicStatus();

        void updateSpecSmooth();

        void updateSpecTilt();

        void updateSpecFollowerCurves();

        void updateSpecFollower();

        void updateSpecDynamic();

        void updateSpecResponse();

        void updateLRMS();

        void updateChannelData();

        void updateOutputGain();

        void updateSGC();

        template <bool force>
        void updateSoloFilter(zldsp::filter::FilterParameters paras);

        void handleAsyncUpdate() override;
    };
}
