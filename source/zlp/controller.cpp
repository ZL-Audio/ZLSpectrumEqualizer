// Copyright (C) 2026 - zsliu98
// This file is part of ZLSpectrumEqualizer
//
// ZLSpectrumEqualizer is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License Version 3 as published by the Free Software Foundation.
//
// ZLSpectrumEqualizer is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License along with ZLSpectrumEqualizer. If not, see <https://www.gnu.org/licenses/>.

#include "controller.hpp"
#include "sample_rate_helper.hpp"
#include "../dsp/filter/gain_compensation/gain_compensation.hpp"
#include "../dsp/splitter/inplace_ms_splitter.hpp"

namespace zlp {
    namespace {
        constexpr size_t kMainInput = 0;
        constexpr size_t kSideChainInput = 2;

        template <typename Function>
        void forEachFrameSegment(const size_t frame_size, const size_t fifo_pos, Function&& process) {
            const size_t first_size = frame_size - fifo_pos;
            process(fifo_pos, 0, first_size);
            if (fifo_pos > 0) {
                process(0, first_size, fifo_pos);
            }
        }

        template <FilterStereo stereo>
        HWY_INLINE void processOutputMS(float* HWY_RESTRICT left, float* HWY_RESTRICT right,
                                        const size_t num_samples) {
            static_assert(stereo == FilterStereo::kMid || stereo == FilterStereo::kSide);
            static constexpr hn::ScalableTag<float> d;
            static constexpr size_t lanes = hn::MaxLanes(d);
            const auto v_gain = hn::Set(d, 0.5f);
            size_t i = 0;
            for (; i + lanes <= num_samples; i += lanes) {
                const auto l = hn::LoadU(d, left + i);
                const auto r = hn::LoadU(d, right + i);
                if constexpr (stereo == FilterStereo::kMid) {
                    const auto mid = hn::Mul(v_gain, hn::Add(l, r));
                    hn::StoreU(mid, d, left + i);
                    hn::StoreU(mid, d, right + i);
                } else {
                    const auto side = hn::Mul(v_gain, hn::Sub(l, r));
                    hn::StoreU(side, d, left + i);
                    hn::StoreU(hn::Neg(side), d, right + i);
                }
            }
            for (; i < num_samples; ++i) {
                if constexpr (stereo == FilterStereo::kMid) {
                    const auto mid = 0.5f * (left[i] + right[i]);
                    left[i] = mid;
                    right[i] = mid;
                } else {
                    const auto side = 0.5f * (left[i] - right[i]);
                    left[i] = side;
                    right[i] = -side;
                }
            }
        }

        zldsp::filter::FilterParameters getEffectiveFilterParameters(
            const zldsp::filter::Empty& filter, const double sample_rate) {
            auto parameters = filter.getParas();
            parameters.freq = std::min(
                parameters.freq, getFrequencyParameterMax(sample_rate));
            return parameters;
        }
    }

    Controller::Controller(juce::AudioProcessor& p) :
        p_ref_(p) {
    }

    void Controller::prepare(const double sample_rate, const size_t) {
        on_bands_.reserve(kBandNum);
        sample_rate_ = sample_rate;
        prepareFFTPlans();
        fft_order_ = fft_extreme_high_->get_order();
        const size_t max_fft_size = 1ULL << fft_order_;
        const size_t max_num_bin_effective = max_fft_size / 2;
        attack_scaling_.resize(max_num_bin_effective);
        release_scaling_.resize(max_num_bin_effective);
        for (auto& input : fft_ins_) {
            input.resize(max_fft_size);
        }
        {
            const std::lock_guard lock(tri_buffer_lock_);
            for (auto& tri_buf : tri_buffers_) {
                for (auto& buf : tri_buf.getBuffer()) {
                    buf.dyn_start = 0;
                    buf.dyn_end = 0;
                    buf.delta.resize(max_num_bin_effective);
                }
            }
        }
        resizeWorkingSpace();

        ideal_.prepare(sample_rate);

        const size_t max_analyzer_hop = (static_cast<size_t>(1) << fft_order_) / 4;
        for (size_t chan = 0; chan < 2; ++chan) {
            pre_analyzer_temp_[chan].resize(max_analyzer_hop);
            side_analyzer_temp_[chan].resize(max_analyzer_hop);
        }
        analyzer_sender_.prepare(sample_rate_, max_analyzer_hop, {2, 2, 2}, 0.1);
        analyzer_sender_.setON(0, true);
        analyzer_sender_.setON(1, true);
        analyzer_sender_.setON(2, true);

        for (size_t chan = 0; chan < 2; ++chan) {
            solo_buffers_[chan].resize(max_analyzer_hop);
            solo_pointers_[chan] = solo_buffers_[chan].data();
        }
        solo_filter_.prepare(sample_rate_, 2, max_analyzer_hop);
        solo_gain_dsp_.prepare(sample_rate_, max_analyzer_hop, 0.5);
        updateSoloFilter<true>(getEffectiveFilterParameters(emptys_[c_solo_idx_], sample_rate_));

        loudness_matcher_.prepare(sample_rate_, 2);
        output_gain_dsp_.prepare(sample_rate_, 2, 0.05);

        to_update_fft_resolution_.check();
        updateFFTResolution();
        p_ref_.setLatencySamples(latency_.load(std::memory_order::seq_cst));
    }

    void Controller::prepareBuffer(const bool main_mono, const bool side_mono, const bool external_side) {
        const bool main_changed = main_mono != c_main_mono_;
        const bool side_changed = external_side != is_ext_side_ || side_mono != c_side_mono_;
        if (!to_update_.check() && !main_changed && !side_changed) {
            return;
        }
        if (main_changed) {
            c_main_mono_ = main_mono;
            to_update_lrms_.signal();
            solo_filter_.reset();
        }
        if (side_changed) {
            c_side_mono_ = side_mono;
            is_ext_side_ = external_side;
            // The previous auxiliary signal must not feed a new detector.
            for (size_t chan = 2; chan < input_fifos_.size(); ++chan) {
                std::ranges::fill(input_fifos_[chan], 0.f);
            }
            for (const auto band : on_bands_) {
                if (dynamic_on_[band]) {
                    spec_dynamic_[band].reset();
                }
            }
        }
        if (to_update_fft_resolution_.check()) {
            updateFFTResolution();
            triggerAsyncUpdate();
        }
        if (to_update_filter_status_.check()) {
            updateFilterStatus();
        }
        if (to_update_dynamic_status_.check()) {
            updateDynamicStatus();
        }
        if (to_update_spec_smooth_.check()) {
            updateSpecSmooth();
        }
        if (to_update_spec_tilt_.check()) {
            updateSpecTilt();
        }
        if (to_update_spec_gate_.check()) {
            spec_gate_ = a_spec_gate_.load(std::memory_order::relaxed) / 4.342944819032518f;
        }
        updateSpecFollower();
        updateSpecDynamic();
        if (to_update_spec_response_.check()) {
            updateSpecResponse();
        }
        if (to_update_lrms_.check()) {
            updateLRMS();
        }
        if (to_update_channel_data_.check()) {
            updateChannelData();
        }
        if (to_update_output_gain_.check()) {
            updateOutputGain();
        }
        output_stereo_ = c_main_mono_ ? FilterStereo::kStereo : a_output_stereo_.load(std::memory_order::relaxed);
        sgc_on_ = a_sgc_on_.load(std::memory_order::relaxed);
        if (sgc_on_ && to_update_sgc_on_.check()) {
            updateSGC();
            output_gain_dsp_.setGainLinear(sgc_gain_linear_ * output_gain_linear_);
        } else if (!sgc_on_) {
            sgc_gain_linear_ = 1.f;
            output_gain_dsp_.setGainLinear(output_gain_linear_);
        }
        const auto solo_status_updated = to_update_solo_.check();
        if (solo_status_updated) {
            const auto solo_whole_idx = a_solo_whole_idx_.load(std::memory_order::relaxed);
            if (solo_whole_idx >= kBandNum || filter_status_[solo_whole_idx] == FilterStatus::kOff) {
                c_solo_on_ = false;
            } else {
                c_solo_on_ = true;
                solo_filter_.reset();
                c_solo_idx_ = solo_whole_idx;
                updateSoloFilter<true>(getEffectiveFilterParameters(emptys_[c_solo_idx_], sample_rate_));
            }
        }
        const auto solo_gain_reset_requested = to_reset_solo_gain_.check();
        if (solo_status_updated || (solo_gain_reset_requested && !c_solo_on_)) {
            solo_gain_dsp_.reset();
        }
        if (to_update_solo_gain_.check()) {
            solo_gain_dsp_.setGainDecibels(a_solo_gain_db_.load(std::memory_order::relaxed));
        }
        auto match_state = loudness_match_state_.load(std::memory_order_relaxed);
        if (match_state == LoudnessMatchState::kStarting) {
            loudness_matcher_.reset();
            loudness_match_state_.compare_exchange_strong(match_state, LoudnessMatchState::kOn,
                                                          std::memory_order_release, std::memory_order_relaxed);
        }
        loudness_matcher_on_ = match_state != LoudnessMatchState::kOff;
        editor_on_ = a_editor_on_.load(std::memory_order::relaxed);
        if (!editor_on_) {
            displayed_gain_.store(1.0, std::memory_order::relaxed);
        }
    }

    void Controller::process(const std::array<float*, 4>& buffer, const size_t num_samples, const bool is_bypass) {
        if (fft_ == nullptr) {
            return;
        }
        size_t offset = 0;
        while (offset < num_samples) {
            const size_t chunk = std::min(num_samples - offset, fft_hop_size_ - fft_count_);
            exchangeFifoSamples(buffer, offset, chunk);

            fft_pos_ += chunk;
            if (fft_pos_ >= fft_size_) {
                fft_pos_ -= fft_size_;
            }
            fft_count_ += chunk;
            if (fft_count_ >= fft_hop_size_) {
                fft_count_ = 0;
                processFrame(is_bypass);
            }

            processOutputChunk(buffer, offset, chunk, is_bypass);
            offset += chunk;
        }
    }

    void Controller::exchangeFifoSamples(const std::array<float*, 4>& buffer, const size_t offset, const size_t chunk) {
        const size_t chunk1 = std::min(chunk, fft_size_ - fft_pos_);
        const size_t chunk2 = chunk - chunk1;

        if (editor_on_) {
            for (size_t chan = 0; chan < 2; ++chan) {
                std::copy_n(input_fifos_[chan].data() + fft_pos_, chunk1,
                            pre_analyzer_temp_[chan].data());
                if (chunk2 > 0) {
                    std::copy_n(input_fifos_[chan].data(), chunk2,
                                pre_analyzer_temp_[chan].data() + chunk1);
                }
                pre_analyzer_ptrs_[chan] = pre_analyzer_temp_[chan].data();
            }

            if (is_ext_side_) {
                for (size_t chan = 2; chan < 4; ++chan) {
                    std::copy_n(input_fifos_[chan].data() + fft_pos_, chunk1,
                                side_analyzer_temp_[chan - 2].data());
                    if (chunk2 > 0) {
                        std::copy_n(input_fifos_[chan].data(), chunk2,
                                    side_analyzer_temp_[chan - 2].data() + chunk1);
                    }
                    side_analyzer_ptrs_[chan - 2] = side_analyzer_temp_[chan - 2].data();
                }
            } else {
                std::fill_n(side_analyzer_temp_[0].data(), chunk, 0.0f);
                std::fill_n(side_analyzer_temp_[1].data(), chunk, 0.0f);
                side_analyzer_ptrs_[0] = side_analyzer_temp_[0].data();
                side_analyzer_ptrs_[1] = side_analyzer_temp_[1].data();
            }
        }

        for (size_t chan = 0; chan < 2; ++chan) {
            std::copy_n(buffer[chan] + offset, chunk1,
                        input_fifos_[chan].data() + fft_pos_);
            if (chunk2 > 0) {
                std::copy_n(buffer[chan] + offset + chunk1, chunk2,
                            input_fifos_[chan].data());
            }
            std::copy_n(output_fifos_[chan].data() + fft_pos_, chunk1,
                        buffer[chan] + offset);
            if (chunk2 > 0) {
                std::copy_n(output_fifos_[chan].data(), chunk2,
                            buffer[chan] + offset + chunk1);
            }
            std::fill_n(output_fifos_[chan].data() + fft_pos_, chunk1, 0.0f);
            if (chunk2 > 0) {
                std::fill_n(output_fifos_[chan].data(), chunk2, 0.0f);
            }
        }
        if ((side_status_ != SideStatus::kNotRequired || editor_on_) && is_ext_side_) {
            for (size_t chan = 2; chan < 4; ++chan) {
                if (buffer[chan] != nullptr) {
                    std::copy_n(buffer[chan] + offset, chunk1,
                                input_fifos_[chan].data() + fft_pos_);
                    if (chunk2 > 0) {
                        std::copy_n(buffer[chan] + offset + chunk1, chunk2,
                                    input_fifos_[chan].data());
                    }
                } else {
                    std::fill_n(input_fifos_[chan].data() + fft_pos_, chunk1, 0.0f);
                    if (chunk2 > 0) {
                        std::fill_n(input_fifos_[chan].data(), chunk2, 0.0f);
                    }
                }
            }
        }
    }

    void Controller::processFrame(const bool is_bypass) {
        const bool needs_detector = side_status_ != SideStatus::kNotRequired;
        const bool share_main_fft = needs_detector && !is_ext_side_;
        if (needs_detector) {
            if (share_main_fft) {
                forwardInputPair(kMainInput);
                computeSideChainPowerFromSpectrum();
            } else {
                analyzeExternalSideChain();
            }
            for (size_t route = 0; route < channel_datas_.size(); ++route) {
                processDynamicBands(channel_datas_[route], tri_buffers_[route]);
            }
        }

        // An internal detector leaves the main FFT ready for synthesis, including during bypass.
        if (!share_main_fft) {
            if (is_bypass || (active_route_mask_ == 0 && !dynamic_delta_on_)) {
                overlapAdd<FrameSource::kDryInput>();
                return;
            }
            forwardInputPair(kMainInput);
        }
        if (!is_bypass) {
            applyMainResponse(dynamic_delta_on_);
        }
        for (size_t chan = 0; chan < fft_out_reals_.size(); ++chan) {
            fft_->backward({fft_out_reals_[chan].data(), fft_out_imags_[chan].data()}, fft_ins_[chan].data()); // NOLINT
        }
        overlapAdd<FrameSource::kInverseFFT>();
    }

    void Controller::forwardInputPair(const size_t first_channel) {
        for (size_t i = 0; i < 2; ++i) {
            const size_t chan = first_channel + i;
            gatherWindowedInput(chan);
            fft_->forward(fft_ins_[chan].data(), {fft_out_reals_[i].data(), fft_out_imags_[i].data()}); // NOLINT
        }
    }

    void Controller::gatherWindowedInput(const size_t chan) {
        const auto* input = input_fifos_[chan].data();
        auto* frame = fft_ins_[chan].data();
        forEachFrameSegment(fft_size_, fft_pos_, [&](size_t fifo_offset, size_t frame_offset, size_t size) {
            zldsp::vector::multiply(frame + frame_offset, input + fifo_offset, window1_.data() + frame_offset, size);
        });
    }

    void Controller::analyzeExternalSideChain() {
        switch (side_status_) {
        case SideStatus::kLR:
            analyzeSideChainPair<SideStatus::kLR>(l_data_, r_data_);
            break;
        case SideStatus::kMS:
            analyzeSideChainPair<SideStatus::kMS>(m_data_, s_data_);
            break;
        case SideStatus::kLRMS:
            forwardInputPair(kSideChainInput);
            computeSideChainPowerFromSpectrum();
            break;
        case SideStatus::kNotRequired:
            break;
        }
    }

    template <Controller::SideStatus channels>
    void Controller::analyzeSideChainPair(ChannelData& ch1, ChannelData& ch2) {
        if constexpr (channels == SideStatus::kMS) {
            gatherWindowedMidSideInput();
        }
        const auto transform = [&](size_t chan, ChannelData& data) {
            if (!data.dynamic_bands.empty() || !stereo_data_.dynamic_bands.empty()) {
                if constexpr (channels == SideStatus::kLR) {
                    gatherWindowedInput(chan);
                }
                fft_->forward_sqr_mag(fft_ins_[chan].data(), data.fft_side_abs_sqr.data()); // NOLINT
            }
        };
        transform(2, ch1);
        transform(3, ch2);
        if (!stereo_data_.dynamic_bands.empty() && stereo_data_.side_end_idx > stereo_data_.side_start_idx) {
            auto* HWY_RESTRICT stereo_abs_sqr = stereo_data_.fft_side_abs_sqr.data();
            const auto* HWY_RESTRICT ch1_abs_sqr = ch1.fft_side_abs_sqr.data();
            const auto* HWY_RESTRICT ch2_abs_sqr = ch2.fft_side_abs_sqr.data();
            const auto start_idx = stereo_data_.side_start_idx;
            const auto end_idx = stereo_data_.side_end_idx;

            for (size_t i = start_idx; i < end_idx; i += lanes) {
                const auto v1 = hn::Load(d, ch1_abs_sqr + i);
                const auto v2 = hn::Load(d, ch2_abs_sqr + i);
                const auto sum = hn::Add(v1, v2);

                if constexpr (channels == SideStatus::kMS) {
                    hn::Store(hn::Add(sum, sum), d, stereo_abs_sqr + i);
                } else {
                    hn::Store(sum, d, stereo_abs_sqr + i);
                }
            }
            spec_smoother_.smoothRange(stereo_data_.fft_side_abs_sqr, stereo_data_.smooth_bounds);
        }
        if (!ch1.dynamic_bands.empty() && ch1.side_end_idx > ch1.side_start_idx) {
            spec_smoother_.smoothRange(ch1.fft_side_abs_sqr, ch1.smooth_bounds);
        }
        if (!ch2.dynamic_bands.empty() && ch2.side_end_idx > ch2.side_start_idx) {
            spec_smoother_.smoothRange(ch2.fft_side_abs_sqr, ch2.smooth_bounds);
        }
    }

    void Controller::gatherWindowedMidSideInput() {
        const auto half = hn::Set(d, 0.5f);
        forEachFrameSegment(fft_size_, fft_pos_, [&](size_t fifo_offset, size_t frame_offset, size_t size) {
            const auto* l_input = input_fifos_[2].data() + fifo_offset;
            const auto* r_input = input_fifos_[3].data() + fifo_offset;
            const auto* window = window1_.data() + frame_offset;
            auto* mid_frame = fft_ins_[2].data() + frame_offset;
            auto* side_frame = fft_ins_[3].data() + frame_offset;
            for (size_t i = 0; i < size; i += lanes) {
                const auto l = hn::Load(d, l_input + i);
                const auto r = hn::Load(d, r_input + i);
                const auto mid = hn::Mul(half, hn::Add(l, r));
                const auto side = hn::Sub(mid, r);
                const auto w = hn::Load(d, window + i);
                hn::Store(hn::Mul(mid, w), d, mid_frame + i);
                hn::Store(hn::Mul(side, w), d, side_frame + i);
            }
        });
    }

    void Controller::computeSideChainPowerFromSpectrum() {
        const auto* HWY_RESTRICT l_real_ptr = fft_out_reals_[0].data();
        const auto* HWY_RESTRICT l_imag_ptr = fft_out_imags_[0].data();
        const auto* HWY_RESTRICT r_real_ptr = fft_out_reals_[1].data();
        const auto* HWY_RESTRICT r_imag_ptr = fft_out_imags_[1].data();

        if (!l_data_.dynamic_bands.empty() && l_data_.side_end_idx > l_data_.side_start_idx) {
            auto* HWY_RESTRICT l_abs_sqr = l_data_.fft_side_abs_sqr.data();
            const auto start_idx = l_data_.side_start_idx;
            const auto end_idx = l_data_.side_end_idx;
            for (size_t i = start_idx; i < end_idx; i += lanes) {
                const auto real_v = hn::Load(d, l_real_ptr + i);
                const auto imag_v = hn::Load(d, l_imag_ptr + i);

                const auto abs_sqr_v = hn::MulAdd(real_v, real_v, hn::Mul(imag_v, imag_v));
                hn::Store(abs_sqr_v, d, l_abs_sqr + i);
            }
            spec_smoother_.smoothRange(l_data_.fft_side_abs_sqr, l_data_.smooth_bounds);
        }
        if (!r_data_.dynamic_bands.empty() && r_data_.side_end_idx > r_data_.side_start_idx) {
            auto* HWY_RESTRICT r_abs_sqr = r_data_.fft_side_abs_sqr.data();
            const auto start_idx = r_data_.side_start_idx;
            const auto end_idx = r_data_.side_end_idx;
            for (size_t i = start_idx; i < end_idx; i += lanes) {
                const auto real_v = hn::Load(d, r_real_ptr + i);
                const auto imag_v = hn::Load(d, r_imag_ptr + i);

                const auto abs_sqr_v = hn::MulAdd(real_v, real_v, hn::Mul(imag_v, imag_v));
                hn::Store(abs_sqr_v, d, r_abs_sqr + i);
            }
            spec_smoother_.smoothRange(r_data_.fft_side_abs_sqr, r_data_.smooth_bounds);
        }
        if (!stereo_data_.dynamic_bands.empty() && stereo_data_.side_end_idx > stereo_data_.side_start_idx) {
            auto* HWY_RESTRICT st_abs_sqr = stereo_data_.fft_side_abs_sqr.data();
            const auto start_idx = stereo_data_.side_start_idx;
            const auto end_idx = stereo_data_.side_end_idx;
            for (size_t i = start_idx; i < end_idx; i += lanes) {
                const auto l_real_v = hn::Load(d, l_real_ptr + i);
                const auto l_imag_v = hn::Load(d, l_imag_ptr + i);
                const auto l_abs_sqr_v = hn::MulAdd(l_real_v, l_real_v, hn::Mul(l_imag_v, l_imag_v));

                const auto r_real_v = hn::Load(d, r_real_ptr + i);
                const auto r_imag_v = hn::Load(d, r_imag_ptr + i);
                const auto r_abs_sqr_v = hn::MulAdd(r_real_v, r_real_v, hn::Mul(r_imag_v, r_imag_v));

                const auto abs_sqr_v = hn::Add(l_abs_sqr_v, r_abs_sqr_v);
                hn::Store(abs_sqr_v, d, st_abs_sqr + i);
            }
            spec_smoother_.smoothRange(stereo_data_.fft_side_abs_sqr, stereo_data_.smooth_bounds);
        }
        if (!m_data_.dynamic_bands.empty() && m_data_.side_end_idx > m_data_.side_start_idx) {
            auto* HWY_RESTRICT m_abs_sqr = m_data_.fft_side_abs_sqr.data();
            const auto quarter_v = hn::Set(d, 0.25f);
            const auto start_idx = m_data_.side_start_idx;
            const auto end_idx = m_data_.side_end_idx;
            for (size_t i = start_idx; i < end_idx; i += lanes) {
                const auto l_real_v = hn::Load(d, l_real_ptr + i);
                const auto r_real_v = hn::Load(d, r_real_ptr + i);
                const auto m_real_v = hn::Add(l_real_v, r_real_v);

                const auto l_imag_v = hn::Load(d, l_imag_ptr + i);
                const auto r_imag_v = hn::Load(d, r_imag_ptr + i);
                const auto m_imag_v = hn::Add(l_imag_v, r_imag_v);

                const auto abs_sqr_v = hn::MulAdd(m_real_v, m_real_v, hn::Mul(m_imag_v, m_imag_v));
                hn::Store(hn::Mul(abs_sqr_v, quarter_v), d, m_abs_sqr + i);
            }
            spec_smoother_.smoothRange(m_data_.fft_side_abs_sqr, m_data_.smooth_bounds);
        }
        if (!s_data_.dynamic_bands.empty() && s_data_.side_end_idx > s_data_.side_start_idx) {
            auto* HWY_RESTRICT s_abs_sqr = s_data_.fft_side_abs_sqr.data();
            const auto quarter_v = hn::Set(d, 0.25f);
            const auto start_idx = s_data_.side_start_idx;
            const auto end_idx = s_data_.side_end_idx;
            for (size_t i = start_idx; i < end_idx; i += lanes) {
                const auto l_real_v = hn::Load(d, l_real_ptr + i);
                const auto r_real_v = hn::Load(d, r_real_ptr + i);
                const auto s_real_v = hn::Sub(l_real_v, r_real_v);

                const auto l_imag_v = hn::Load(d, l_imag_ptr + i);
                const auto r_imag_v = hn::Load(d, r_imag_ptr + i);
                const auto s_imag_v = hn::Sub(l_imag_v, r_imag_v);

                const auto abs_sqr_v = hn::MulAdd(s_real_v, s_real_v, hn::Mul(s_imag_v, s_imag_v));
                hn::Store(hn::Mul(abs_sqr_v, quarter_v), d, s_abs_sqr + i);
            }
            spec_smoother_.smoothRange(s_data_.fft_side_abs_sqr, s_data_.smooth_bounds);
        }
    }

    void Controller::processDynamicBands(ChannelData& data,
                                         zlchore::thread::TriBuffer<SharedData>& shared_data) {
        if (data.dynamic_bands.empty()) {
            return;
        }
        const auto dyn_start = data.dynamic_start_idx;
        const auto dyn_end = data.dynamic_end_idx;
        if (dyn_start >= dyn_end) {
            return;
        }

        const auto start_idx = data.require_relative ? 0 : dyn_start;
        const auto end_idx = data.require_relative ? num_bin_effective_ : dyn_end;
        if (start_idx >= end_idx) {
            return;
        }

        auto* HWY_RESTRICT side_ptr = data.fft_side_abs_sqr.data();
        auto* HWY_RESTRICT dynamic_ptr = data.dynamic_response.data();

        // apply tilt to side-chain (in linear)
        {
            const auto* HWY_RESTRICT tilt_ptr = spec_tilter_.getTilt().data();
            for (size_t i = start_idx; i < end_idx; i += lanes) {
                const auto v = hn::Load(d, side_ptr + i);
                const auto v_tilt = hn::Load(d, tilt_ptr + i);
                hn::Store(hn::Mul(v, v_tilt), d, side_ptr + i);
            }
        }

        // calculate relative_avg if required (in linear, convert to log)
        float relative_avg = 0.0f;
        if (data.require_relative) {
            auto v_sum = hn::Zero(d);
            for (size_t i = start_idx; i < end_idx; i += lanes) {
                v_sum = hn::Add(v_sum, hn::Load(d, side_ptr + i));
            }
            const float sum = hn::ReduceSum(d, v_sum);
            relative_avg = std::log(std::max(sum / static_cast<float>(end_idx - start_idx), 1e-24f));
        }

        // calculate band_avg of each dynamic band if required (in linear, convert to log)
        for (const auto band : data.dynamic_bands) {
            switch (dynamic_mode_[band]) {
            case DynamicMode::kAbsolute: {
                band_avgs_[band] = 0.f;
                break;
            }
            case DynamicMode::kBand: {
                const auto b_start = spec_response_[band].getDiffStartIdx();
                const auto b_end = spec_response_[band].getDiffEndIdx();
                if (b_end > b_start) {
                    auto v_sum = hn::Zero(d);
                    for (size_t j = b_start; j < b_end; j += lanes) {
                        v_sum = hn::Add(v_sum, hn::Load(d, side_ptr + j));
                    }
                    const float sum = hn::ReduceSum(d, v_sum);
                    band_avgs_[band] = std::log(std::max(sum / static_cast<float>(b_end - b_start), 1e-24f));
                } else {
                    band_avgs_[band] = 0.f;
                }
                break;
            }
            case DynamicMode::kRelative: {
                band_avgs_[band] = relative_avg;
                break;
            }
            }

            if (dynamic_mode_[band] == DynamicMode::kBand || dynamic_mode_[band] == DynamicMode::kRelative) {
                const auto band_avg = band_avgs_[band];
                if (band_avg < spec_gate_) {
                    if (band_avg < spec_gate_ - 4.f) {
                        band_avgs_[band] = 0.0f;
                    } else {
                        const float t = (band_avg - (spec_gate_ - 4.0f)) / 4.0f;
                        band_avgs_[band] *= t;
                    }
                }
            }
        }

        // convert side-chain from abs sqr to log
        {
            const auto v_min = hn::Set(d, 1e-24f);
            for (size_t i = dyn_start; i < dyn_end; i += lanes) {
                const auto v = hn::Load(d, side_ptr + i);
                hn::Store(hn::Log(d, hn::Max(v, v_min)), d, side_ptr + i);
            }
        }

        std::fill(dynamic_ptr + dyn_start, dynamic_ptr + dyn_end, 0.0f);
        if (dynamic_delta_on_) {
            auto* HWY_RESTRICT delta_ptr = data.delta_response.data();
            auto* HWY_RESTRICT band_ptr = dynamic_band_response_.data();
            std::fill(delta_ptr + dyn_start, delta_ptr + dyn_end, 0.0f);

            // Keep every band's detector state and displayed curve updated, but
            // accumulate the audible difference only for delta-enabled bands.
            for (const auto band : data.dynamic_bands) {
                if (!dynamic_delta_[band]) {
                    if (dynamic_bypass_[band]) {
                        spec_dynamic_[band].process<true, true>(side_ptr, dynamic_ptr,
                                                                spec_response_[band], spec_follower_[band],
                                                                band_avgs_[band]);
                    } else {
                        spec_dynamic_[band].process<true, false>(side_ptr, dynamic_ptr,
                                                                 spec_response_[band], spec_follower_[band],
                                                                 band_avgs_[band]);
                    }
                    continue;
                }

                if (dynamic_bypass_[band]) {
                    spec_dynamic_[band].process<false, true>(side_ptr, band_ptr,
                                                             spec_response_[band], spec_follower_[band],
                                                             band_avgs_[band]);
                    continue;
                }
                spec_dynamic_[band].process<false, false>(side_ptr, band_ptr,
                                                          spec_response_[band], spec_follower_[band],
                                                          band_avgs_[band]);

                const auto band_start = spec_response_[band].getDiffStartIdx();
                const auto band_end = spec_response_[band].getDiffEndIdx();
                for (size_t i = band_start; i < band_end; i += lanes) {
                    const auto v_band = hn::Load(d, band_ptr + i);
                    const auto v_dynamic = hn::Load(d, dynamic_ptr + i);
                    const auto v_delta = hn::Load(d, delta_ptr + i);
                    hn::Store(hn::Add(v_dynamic, v_band), d, dynamic_ptr + i);
                    hn::Store(hn::Add(v_delta, v_band), d, delta_ptr + i);
                }
            }
        } else {
            // process each dynamic band
            for (const auto band : data.dynamic_bands) {
                if (dynamic_bypass_[band]) {
                    spec_dynamic_[band].process<true, true>(side_ptr, dynamic_ptr,
                                                            spec_response_[band], spec_follower_[band], band_avgs_[band]);
                } else {
                    spec_dynamic_[band].process<true, false>(side_ptr, dynamic_ptr,
                                                             spec_response_[band], spec_follower_[band], band_avgs_[band]);
                }
            }
        }

        if (editor_on_) {
            auto& shared_buffer = shared_data.getWriter();
            if (shared_buffer.delta.size() != num_bin_effective_) {
                shared_buffer.delta.resize(num_bin_effective_);
            }
            shared_buffer.dyn_start = dyn_start;
            shared_buffer.dyn_end = dyn_end;
            std::copy_n(dynamic_ptr + dyn_start, dyn_end - dyn_start, shared_buffer.delta.data() + dyn_start);
            shared_data.publish();
        }

        if (dynamic_delta_on_) {
            auto* HWY_RESTRICT delta_ptr = data.delta_response.data();
            for (size_t i = dyn_start; i < dyn_end; i += lanes) {
                const auto v_delta = hn::Load(d, delta_ptr + i);
                hn::Store(hn::Exp(d, v_delta), d, delta_ptr + i);
            }
        } else {
            const auto* HWY_RESTRICT static_ptr = data.static_response.data();
            for (size_t i = dyn_start; i < dyn_end; i += lanes) {
                const auto v_dynamic = hn::Load(d, dynamic_ptr + i);
                const auto v_static = hn::Load(d, static_ptr + i);
                hn::Store(hn::Mul(hn::Exp(d, v_dynamic), v_static), d, dynamic_ptr + i);
            }
        }
    }

    void Controller::applyMainResponse(const bool is_delta) {
        static constexpr auto responses = []<size_t... Masks>(std::index_sequence<Masks...>) {
            return std::array{&Controller::applyChannelResponses<Masks>...};
        }(std::make_index_sequence<32>{});
        const auto mask = is_delta ? delta_route_mask_ : active_route_mask_;
        (this->*responses[mask])(is_delta);
    }

    template <size_t channel_mask>
    void Controller::applyChannelResponses(const bool is_delta) {
        constexpr bool has_stereo = (channel_mask & 1) != 0;
        constexpr bool has_l = (channel_mask & 2) != 0;
        constexpr bool has_r = (channel_mask & 4) != 0;
        constexpr bool has_m = (channel_mask & 8) != 0;
        constexpr bool has_s = (channel_mask & 16) != 0;

        auto* HWY_RESTRICT l_real_ptr = fft_out_reals_[0].data();
        auto* HWY_RESTRICT l_imag_ptr = fft_out_imags_[0].data();
        auto* HWY_RESTRICT r_real_ptr = fft_out_reals_[1].data();
        auto* HWY_RESTRICT r_imag_ptr = fft_out_imags_[1].data();

        const float* HWY_RESTRICT stereo_res_ptr = is_delta
                                                       ? stereo_data_.delta_response.data()
                                                       : stereo_data_.dynamic_response.data();
        const float* HWY_RESTRICT l_res_ptr = is_delta
                                                  ? l_data_.delta_response.data()
                                                  : l_data_.dynamic_response.data();
        const float* HWY_RESTRICT r_res_ptr = is_delta
                                                  ? r_data_.delta_response.data()
                                                  : r_data_.dynamic_response.data();
        const float* HWY_RESTRICT m_res_ptr = is_delta
                                                  ? m_data_.delta_response.data()
                                                  : m_data_.dynamic_response.data();
        const float* HWY_RESTRICT s_res_ptr = is_delta
                                                  ? s_data_.delta_response.data()
                                                  : s_data_.dynamic_response.data();

        const auto v_half = hn::Set(d, 0.5f);

        // Apply M/S before L/R so recombination cannot leak back into a cut channel.
        if (is_delta) {
            for (size_t i = 0; i < num_bin_effective_; i += lanes) {
                const auto vl_dry_real = hn::Load(d, l_real_ptr + i);
                const auto vl_dry_imag = hn::Load(d, l_imag_ptr + i);
                const auto vr_dry_real = hn::Load(d, r_real_ptr + i);
                const auto vr_dry_imag = hn::Load(d, r_imag_ptr + i);
                auto vl_real = vl_dry_real;
                auto vl_imag = vl_dry_imag;
                auto vr_real = vr_dry_real;
                auto vr_imag = vr_dry_imag;

                if constexpr (has_stereo) {
                    const auto v_res = hn::Load(d, stereo_res_ptr + i);
                    vl_real = hn::Mul(vl_real, v_res);
                    vl_imag = hn::Mul(vl_imag, v_res);
                    vr_real = hn::Mul(vr_real, v_res);
                    vr_imag = hn::Mul(vr_imag, v_res);
                }

                if constexpr (has_m || has_s) {
                    auto vm_real = hn::Mul(hn::Add(vl_real, vr_real), v_half);
                    auto vs_real = hn::Mul(hn::Sub(vl_real, vr_real), v_half);
                    auto vm_imag = hn::Mul(hn::Add(vl_imag, vr_imag), v_half);
                    auto vs_imag = hn::Mul(hn::Sub(vl_imag, vr_imag), v_half);

                    if constexpr (has_m) {
                        const auto vm_res = hn::Load(d, m_res_ptr + i);
                        vm_real = hn::Mul(vm_real, vm_res);
                        vm_imag = hn::Mul(vm_imag, vm_res);
                    }

                    if constexpr (has_s) {
                        const auto vs_res = hn::Load(d, s_res_ptr + i);
                        vs_real = hn::Mul(vs_real, vs_res);
                        vs_imag = hn::Mul(vs_imag, vs_res);
                    }

                    vl_real = hn::Add(vm_real, vs_real);
                    vr_real = hn::Sub(vm_real, vs_real);
                    vl_imag = hn::Add(vm_imag, vs_imag);
                    vr_imag = hn::Sub(vm_imag, vs_imag);
                }

                if constexpr (has_l) {
                    const auto vl_res = hn::Load(d, l_res_ptr + i);
                    vl_real = hn::Mul(vl_real, vl_res);
                    vl_imag = hn::Mul(vl_imag, vl_res);
                }

                if constexpr (has_r) {
                    const auto vr_res = hn::Load(d, r_res_ptr + i);
                    vr_real = hn::Mul(vr_real, vr_res);
                    vr_imag = hn::Mul(vr_imag, vr_res);
                }

                hn::Store(hn::Sub(vl_real, vl_dry_real), d, l_real_ptr + i);
                hn::Store(hn::Sub(vl_imag, vl_dry_imag), d, l_imag_ptr + i);
                hn::Store(hn::Sub(vr_real, vr_dry_real), d, r_real_ptr + i);
                hn::Store(hn::Sub(vr_imag, vr_dry_imag), d, r_imag_ptr + i);
            }
        } else {
            for (size_t i = 0; i < num_bin_effective_; i += lanes) {
                auto vl_real = hn::Load(d, l_real_ptr + i);
                auto vl_imag = hn::Load(d, l_imag_ptr + i);
                auto vr_real = hn::Load(d, r_real_ptr + i);
                auto vr_imag = hn::Load(d, r_imag_ptr + i);

                if constexpr (has_stereo) {
                    const auto v_res = hn::Load(d, stereo_res_ptr + i);
                    vl_real = hn::Mul(vl_real, v_res);
                    vl_imag = hn::Mul(vl_imag, v_res);
                    vr_real = hn::Mul(vr_real, v_res);
                    vr_imag = hn::Mul(vr_imag, v_res);
                }

                if constexpr (has_m || has_s) {
                    auto vm_real = hn::Mul(hn::Add(vl_real, vr_real), v_half);
                    auto vs_real = hn::Mul(hn::Sub(vl_real, vr_real), v_half);
                    auto vm_imag = hn::Mul(hn::Add(vl_imag, vr_imag), v_half);
                    auto vs_imag = hn::Mul(hn::Sub(vl_imag, vr_imag), v_half);

                    if constexpr (has_m) {
                        const auto vm_res = hn::Load(d, m_res_ptr + i);
                        vm_real = hn::Mul(vm_real, vm_res);
                        vm_imag = hn::Mul(vm_imag, vm_res);
                    }

                    if constexpr (has_s) {
                        const auto vs_res = hn::Load(d, s_res_ptr + i);
                        vs_real = hn::Mul(vs_real, vs_res);
                        vs_imag = hn::Mul(vs_imag, vs_res);
                    }

                    vl_real = hn::Add(vm_real, vs_real);
                    vr_real = hn::Sub(vm_real, vs_real);
                    vl_imag = hn::Add(vm_imag, vs_imag);
                    vr_imag = hn::Sub(vm_imag, vs_imag);
                }

                if constexpr (has_l) {
                    const auto vl_res = hn::Load(d, l_res_ptr + i);
                    vl_real = hn::Mul(vl_real, vl_res);
                    vl_imag = hn::Mul(vl_imag, vl_res);
                }

                if constexpr (has_r) {
                    const auto vr_res = hn::Load(d, r_res_ptr + i);
                    vr_real = hn::Mul(vr_real, vr_res);
                    vr_imag = hn::Mul(vr_imag, vr_res);
                }

                hn::Store(vl_real, d, l_real_ptr + i);
                hn::Store(vl_imag, d, l_imag_ptr + i);
                hn::Store(vr_real, d, r_real_ptr + i);
                hn::Store(vr_imag, d, r_imag_ptr + i);
            }
        }

        {
            const size_t i = num_bin_effective_;
            const size_t res_i = num_bin_effective_ - 1;

            const auto vl_dry_real = l_real_ptr[i];
            const auto vl_dry_imag = l_imag_ptr[i];
            const auto vr_dry_real = r_real_ptr[i];
            const auto vr_dry_imag = r_imag_ptr[i];
            auto vl_real = vl_dry_real;
            auto vl_imag = vl_dry_imag;
            auto vr_real = vr_dry_real;
            auto vr_imag = vr_dry_imag;

            if constexpr (has_stereo) {
                const auto v_res = stereo_res_ptr[res_i];
                vl_real *= v_res;
                vl_imag *= v_res;
                vr_real *= v_res;
                vr_imag *= v_res;
            }

            if constexpr (has_m || has_s) {
                auto vm_real = (vl_real + vr_real) * 0.5f;
                auto vs_real = (vl_real - vr_real) * 0.5f;
                auto vm_imag = (vl_imag + vr_imag) * 0.5f;
                auto vs_imag = (vl_imag - vr_imag) * 0.5f;

                if constexpr (has_m) {
                    const auto vm_res = m_res_ptr[res_i];
                    vm_real *= vm_res;
                    vm_imag *= vm_res;
                }

                if constexpr (has_s) {
                    const auto vs_res = s_res_ptr[res_i];
                    vs_real *= vs_res;
                    vs_imag *= vs_res;
                }

                vl_real = vm_real + vs_real;
                vr_real = vm_real - vs_real;
                vl_imag = vm_imag + vs_imag;
                vr_imag = vm_imag - vs_imag;
            }

            if constexpr (has_l) {
                const auto vl_res = l_res_ptr[res_i];
                vl_real *= vl_res;
                vl_imag *= vl_res;
            }

            if constexpr (has_r) {
                const auto vr_res = r_res_ptr[res_i];
                vr_real *= vr_res;
                vr_imag *= vr_res;
            }

            if (is_delta) {
                vl_real -= vl_dry_real;
                vl_imag -= vl_dry_imag;
                vr_real -= vr_dry_real;
                vr_imag -= vr_dry_imag;
            }

            l_real_ptr[i] = vl_real;
            l_imag_ptr[i] = vl_imag;
            r_real_ptr[i] = vr_real;
            r_imag_ptr[i] = vr_imag;
        }
    }

    template <Controller::FrameSource source>
    void Controller::overlapAdd() {
        constexpr bool dry = source == FrameSource::kDryInput;
        const auto* window = dry ? window_bypass_.data() : window2_.data();
        forEachFrameSegment(fft_size_, fft_pos_, [&](size_t fifo_offset, size_t frame_offset, size_t size) {
            for (size_t chan = 0; chan < output_fifos_.size(); ++chan) {
                const auto* input = dry ? input_fifos_[chan].data() + fifo_offset
                                        : fft_ins_[chan].data() + frame_offset;
                auto* output = output_fifos_[chan].data() + fifo_offset;
                for (size_t i = 0; i < size; i += lanes) {
                    const auto sample = hn::Load(d, input + i);
                    const auto w = hn::Load(d, window + frame_offset + i);
                    const auto previous = hn::Load(d, output + i);
                    hn::Store(hn::MulAdd(w, sample, previous), d, output + i);
                }
            }
        });
    }

    void Controller::processOutputChunk(const std::array<float*, 4>& buffer, const size_t offset, const size_t chunk,
                                        const bool is_bypass) {
        for (size_t chan = 0; chan < post_analyzer_ptrs_.size(); ++chan) {
            post_analyzer_ptrs_[chan] = buffer[chan] + offset;
        }
        const bool solo_active = editor_on_ && c_solo_on_;
        if (!solo_active) {
            if (editor_on_ && loudness_matcher_on_) {
                loudness_matcher_.processPre(pre_analyzer_ptrs_, chunk);
                loudness_matcher_.processPost(post_analyzer_ptrs_, chunk);
            }
            if (is_bypass) {
                output_gain_dsp_.process<true>(post_analyzer_ptrs_, chunk);
            } else {
                output_gain_dsp_.process<false>(post_analyzer_ptrs_, chunk);
            }
        }

        if (editor_on_) {
            displayed_gain_.store(output_gain_dsp_.getCurrentGainLinear(), std::memory_order_relaxed);
            analyzer_sender_.process({pre_analyzer_ptrs_, post_analyzer_ptrs_, side_analyzer_ptrs_}, chunk);
            if (solo_active) {
                processSoloChunk(chunk, is_bypass);
            }
        }
        if (is_bypass) {
            return;
        }
        switch (output_stereo_) {
        case FilterStereo::kStereo: {
            break;
        }
        case FilterStereo::kLeft: {
            std::memset(post_analyzer_ptrs_[1], 0, chunk * sizeof(float));
            break;
        }
        case FilterStereo::kRight: {
            std::memset(post_analyzer_ptrs_[0], 0, chunk * sizeof(float));
            break;
        }
        case FilterStereo::kMid: {
            processOutputMS<FilterStereo::kMid>(post_analyzer_ptrs_[0], post_analyzer_ptrs_[1], chunk);
            break;
        }
        case FilterStereo::kSide: {
            processOutputMS<FilterStereo::kSide>(post_analyzer_ptrs_[0], post_analyzer_ptrs_[1], chunk);
            break;
        }
        }
    }

    void Controller::processSoloChunk(const size_t chunk, const bool is_bypass) {
        switch (lrms_[c_solo_idx_]) {
        case FilterStereo::kStereo: {
            std::copy_n(pre_analyzer_ptrs_[0], chunk, solo_pointers_[0]);
            std::copy_n(pre_analyzer_ptrs_[1], chunk, solo_pointers_[1]);
            solo_filter_.process(solo_pointers_, chunk);
            break;
        }
        case FilterStereo::kLeft: {
            std::memset(solo_pointers_[1], 0, chunk * sizeof(float));
            std::copy_n(pre_analyzer_ptrs_[0], chunk, solo_pointers_[0]);
            solo_filter_.process({&solo_pointers_[0], 1}, chunk);
            break;
        }
        case FilterStereo::kRight: {
            std::memset(solo_pointers_[0], 0, chunk * sizeof(float));
            std::copy_n(pre_analyzer_ptrs_[1], chunk, solo_pointers_[1]);
            solo_filter_.process({&solo_pointers_[1], 1}, chunk);
            break;
        }
        case FilterStereo::kMid: {
            std::copy_n(pre_analyzer_ptrs_[0], chunk, solo_pointers_[0]);
            std::copy_n(pre_analyzer_ptrs_[1], chunk, solo_pointers_[1]);
            zldsp::splitter::InplaceMSSplitter<float>::split(
                solo_pointers_[0], solo_pointers_[1], chunk);
            solo_filter_.process({&solo_pointers_[0], 1}, chunk);
            std::memset(solo_pointers_[1], 0, chunk * sizeof(float));
            zldsp::splitter::InplaceMSSplitter<float>::combine(
                solo_pointers_[0], solo_pointers_[1], chunk);
            break;
        }
        case FilterStereo::kSide: {
            std::copy_n(pre_analyzer_ptrs_[0], chunk, solo_pointers_[0]);
            std::copy_n(pre_analyzer_ptrs_[1], chunk, solo_pointers_[1]);
            zldsp::splitter::InplaceMSSplitter<float>::split(
                solo_pointers_[0], solo_pointers_[1], chunk);
            solo_filter_.process({&solo_pointers_[1], 1}, chunk);
            std::memset(solo_pointers_[0], 0, chunk * sizeof(float));
            zldsp::splitter::InplaceMSSplitter<float>::combine(
                solo_pointers_[0], solo_pointers_[1], chunk);
            break;
        }
        }
        if (!is_bypass) {
            solo_gain_dsp_.process(solo_pointers_, chunk);
            std::copy_n(solo_pointers_[0], chunk, post_analyzer_ptrs_[0]);
            std::copy_n(solo_pointers_[1], chunk, post_analyzer_ptrs_[1]);
        }
    }

    void Controller::prepareFFTPlans() {
        const auto fft_medium_order = getMediumFFTOrder(sample_rate_);
        fft_extreme_low_ = std::make_unique<zldsp::fft::RFFT<float>>(fft_medium_order - 3);
        fft_very_low_ = std::make_unique<zldsp::fft::RFFT<float>>(fft_medium_order - 2);
        fft_low_ = std::make_unique<zldsp::fft::RFFT<float>>(fft_medium_order - 1);
        fft_medium_ = std::make_unique<zldsp::fft::RFFT<float>>(fft_medium_order);
        fft_high_ = std::make_unique<zldsp::fft::RFFT<float>>(fft_medium_order + 1);
        fft_very_high_ = std::make_unique<zldsp::fft::RFFT<float>>(fft_medium_order + 2);
        fft_extreme_high_ = std::make_unique<zldsp::fft::RFFT<float>>(fft_medium_order + 3);
    }

    void Controller::resizeWorkingSpace() {
        fft_size_ = static_cast<size_t>(1) << fft_order_;
        fft_hop_size_ = fft_size_ / 4;
        num_bin_ = fft_size_ / 2 + 1;
        num_bin_effective_ = fft_size_ / 2;
        ws_.resize(num_bin_);
        zldsp::filter::IdealBase<float>::calculateWs(ws_);
        ws_.resize(num_bin_effective_);

        window1_.resize(fft_size_);
        window2_.resize(fft_size_);
        window_bypass_.resize(fft_size_);

        zldsp::fft::createPeriodicHanning(std::span{window1_.data(), window1_.size()},
                                          2.f / static_cast<float>(fft_size_));
        const auto v_window2_scale = hn::Set(d, static_cast<float>(fft_size_) / 3.f);
        const auto v_bypass_scale = hn::Set(d, static_cast<float>(fft_size_ * fft_size_) / 6.f);
        for (size_t i = 0; i < fft_size_; i += lanes) {
            const auto v_window1 = hn::Load(d, window1_.data() + i);
            const auto v_window2 = hn::Mul(v_window1, v_window2_scale);
            hn::Store(v_window2, d, window2_.data() + i);
            const auto v_window_bypass = hn::Mul(hn::Mul(v_window1, v_window1), v_bypass_scale);
            hn::Store(v_window_bypass, d, window_bypass_.data() + i);
        }

        for (auto& fifo : input_fifos_) {
            fifo.resize(fft_size_);
            std::ranges::fill(fifo, 0.f);
        }
        for (auto& fifo : output_fifos_) {
            fifo.resize(fft_size_);
            std::ranges::fill(fifo, 0.f);
        }
        for (auto& fifo : fft_out_reals_) {
            fifo.resize(num_bin_);
        }
        for (auto& fifo : fft_out_imags_) {
            fifo.resize(num_bin_);
        }
        dynamic_band_response_.resize(num_bin_effective_);

        for (auto& response : spec_response_) {
            response.prepare(fft_size_);
        }
        for (auto& follower : spec_follower_) {
            follower.prepare(sample_rate_, fft_size_);
        }
        for (auto& dynamic : spec_dynamic_) {
            dynamic.prepare(fft_size_);
        }
        spec_smoother_.prepare(fft_size_);
        spec_tilter_.prepare(fft_size_);

        for (auto& channel_data : channel_datas_) {
            channel_data.bands.resize(kBandNum);
            channel_data.dynamic_bands.resize(kBandNum);

            channel_data.static_response.resize(num_bin_effective_);
            channel_data.fft_side_abs_sqr.resize(num_bin_);
            channel_data.dynamic_response.resize(num_bin_effective_);
            channel_data.delta_response.resize(num_bin_effective_);
            std::ranges::fill(channel_data.delta_response, 1.0f);
        }
    }

    void Controller::updateFFTResolution() {
        const auto fft_resolution = a_fft_resolution_.load(std::memory_order_relaxed);
        switch (fft_resolution) {
        case FFTResolution::kExtremeLow: {
            fft_ = fft_extreme_low_.get();
            break;
        }
        case FFTResolution::kVeryLow: {
            fft_ = fft_very_low_.get();
            break;
        }
        case FFTResolution::kLow: {
            fft_ = fft_low_.get();
            break;
        }
        case FFTResolution::kMedium: {
            fft_ = fft_medium_.get();
            break;
        }
        case FFTResolution::kHigh: {
            fft_ = fft_high_.get();
            break;
        }
        case FFTResolution::kVeryHigh: {
            fft_ = fft_very_high_.get();
            break;
        }
        case FFTResolution::kExtremeHigh: {
            fft_ = fft_extreme_high_.get();
            break;
        }
        }

        fft_order_ = fft_->get_order();
        resizeWorkingSpace();

        fft_pos_ = 0;
        fft_count_ = 0;

        latency_.store(static_cast<int>(fft_->get_size()), std::memory_order::seq_cst);

        std::ranges::fill(to_update_bases_, true);
        std::ranges::fill(to_update_channel_static_, true);
        std::ranges::fill(to_update_channel_smooth_bounds_, true);
        to_update_.signal();
        to_update_filter_status_.signal();
        to_update_dynamic_status_.signal();
        to_update_lrms_.signal();
        to_update_spec_response_.signal();
        to_update_channel_data_.signal();
        to_update_spec_smooth_.signal();
        to_update_spec_tilt_.signal();
        to_update_spec_gate_.signal();
        applied_attack_skew_ = kUnsetFollowerSkew;
        applied_release_skew_ = kUnsetFollowerSkew;
        to_update_spec_follower_curves_.signal();
        for (size_t band = 0; band < kBandNum; ++band) {
            to_update_spec_threshold_[band].signal();
            to_update_spec_knee_[band].signal();
        }
    }

    void Controller::updateFilterStatus() {
        on_bands_.clear();
        for (size_t band = 0; band < kBandNum; band++) {
            const auto filter_status = a_filter_status_[band].load(std::memory_order::relaxed);
            const bool reset = to_reset_band_[band].check();
            if (c_solo_on_ && c_solo_idx_ == band && (reset || filter_status == FilterStatus::kOff)) {
                c_solo_on_ = false;
                solo_filter_.reset();
                solo_gain_dsp_.reset();
            }
            if (reset || filter_status != filter_status_[band]) {
                filter_status_[band] = filter_status;
                to_update_bases_[band] = true;
                const auto lrms = static_cast<size_t>(lrms_[band]);
                to_update_channel_static_[lrms] = true;
                if (dynamic_on_[band]) {
                    to_update_channel_smooth_bounds_[lrms] = true;
                    if (reset || filter_status == FilterStatus::kOn) {
                        spec_dynamic_[band].reset();
                    }
                }
            }
            if (filter_status == FilterStatus::kOn) {
                on_bands_.emplace_back(band);
            }
        }
        to_update_dynamic_status_.signal();
        to_update_lrms_.signal();
        to_update_spec_response_.signal();
        to_update_channel_data_.signal();
    }

    void Controller::updateDynamicStatus() {
        has_dynamic_bands_ = false;
        dynamic_delta_on_ = false;
        for (const auto& band : on_bands_) {
            dynamic_bypass_[band] = a_dynamic_bypass_[band].load(std::memory_order::relaxed);
            const auto dynamic_mode = a_dynamic_mode_[band].load(std::memory_order::relaxed);
            if (dynamic_mode != dynamic_mode_[band]) {
                dynamic_mode_[band] = dynamic_mode;
                const auto lrms = static_cast<size_t>(lrms_[band]);
                to_update_channel_smooth_bounds_[lrms] = true;
                to_update_channel_data_.signal();
                to_update_spec_threshold_[band].signal();
            }

            const bool dynamic_on = a_dynamic_on_[band].load(std::memory_order::relaxed)
                && zldsp::filter::isGainFilter(emptys_[band].getFilterType());
            has_dynamic_bands_ |= dynamic_on;
            if (dynamic_on != dynamic_on_[band]) {
                dynamic_on_[band] = dynamic_on;
                if (dynamic_on) {
                    spec_dynamic_[band].reset();
                }
                to_update_empty_targets_[band].signal();
                const auto lrms = static_cast<size_t>(lrms_[band]);
                to_update_channel_smooth_bounds_[lrms] = true;
                to_update_lrms_.signal();
                to_update_spec_response_.signal();
                to_update_channel_data_.signal();
            }

            const auto dynamic_delta = a_dynamic_delta_[band].load(std::memory_order::relaxed) && dynamic_on_[band];
            dynamic_delta_on_ |= dynamic_delta;
            if (dynamic_delta != dynamic_delta_[band]) {
                dynamic_delta_[band] = dynamic_delta;
                to_update_channel_data_.signal();
            }
        }
    }

    void Controller::updateSpecSmooth() {
        const auto value = a_spec_smooth_value_.load(std::memory_order::relaxed);
        const auto smooth = static_cast<float>(std::pow(12.0, 0.02 * static_cast<double>(value) - 2.));
        const auto type = a_spec_smooth_type_.load(std::memory_order::relaxed);
        if (type == zldsp::filter::SpecSmoother<float>::SmoothMethod::kOCT) {
            spec_smoother_.setSmooth(smooth, sample_rate_, type);
        } else {
            spec_smoother_.setSmooth(smooth * 6.f, sample_rate_, type);
        }

        std::ranges::fill(to_update_channel_smooth_bounds_, true);
        to_update_channel_data_.signal();
    }

    void Controller::updateSpecTilt() {
        const auto slope = a_spec_tilt_slope_.load(std::memory_order::relaxed);
        spec_tilter_.setTiltSlope(sample_rate_, slope);
    }

    void Controller::updateSpecFollowerCurves() {
        const auto attack_skew = a_spec_skew_attack_.load(std::memory_order::relaxed) * 0.02f;
        const auto release_skew = a_spec_skew_release_.load(std::memory_order::relaxed) * 0.02f;
        const double bin_width = sample_rate_ / static_cast<double>(fft_size_);

        if (!juce::exactlyEqual(applied_attack_skew_, attack_skew)) {
            attack_scaling_.resize(num_bin_effective_);
            zldsp::filter::SpecFollower<float>::fillScaling(bin_width, attack_skew, attack_scaling_);
            applied_attack_skew_ = attack_skew;
            stale_attack_tables_.set();
        }
        if (!juce::exactlyEqual(applied_release_skew_, release_skew)) {
            release_scaling_.resize(num_bin_effective_);
            zldsp::filter::SpecFollower<float>::fillScaling(bin_width, release_skew, release_scaling_);
            applied_release_skew_ = release_skew;
            stale_release_tables_.set();
        }
    }

    void Controller::updateSpecFollower() {
        if (!has_dynamic_bands_) {
            return;
        }
        if (to_update_spec_follower_curves_.check()) {
            updateSpecFollowerCurves();
        }
        for (const auto& band : on_bands_) {
            if (!dynamic_on_[band]) {
                continue;
            }
            const bool attack_changed = to_update_spec_attack_[band].check();
            const bool release_changed = to_update_spec_release_[band].check();
            if (attack_changed || stale_attack_tables_[band]) {
                const auto attack = a_spec_attack_[band].load(std::memory_order::relaxed);
                spec_follower_[band].updateAttack(attack, attack_scaling_);
                stale_attack_tables_.reset(band);
            }
            if (release_changed || stale_release_tables_[band]) {
                const auto release = a_spec_release_[band].load(std::memory_order::relaxed);
                spec_follower_[band].updateRelease(release, release_scaling_);
                stale_release_tables_.reset(band);
            }
        }
    }

    void Controller::updateSpecDynamic() {
        for (const auto& band : on_bands_) {
            const bool threshold_changed = to_update_spec_threshold_[band].check();
            const bool knee_changed = to_update_spec_knee_[band].check();
            if (threshold_changed || knee_changed) {
                float threshold = 0.0f;
                if (dynamic_mode_[band] == DynamicMode::kAbsolute) {
                    threshold = a_spec_threshold_abs_[band].load(std::memory_order::relaxed);
                } else if (dynamic_mode_[band] == DynamicMode::kBand) {
                    threshold = a_spec_threshold_band_[band].load(std::memory_order::relaxed);
                } else if (dynamic_mode_[band] == DynamicMode::kRelative) {
                    threshold = a_spec_threshold_rel_[band].load(std::memory_order::relaxed);
                }
                const auto knee = a_spec_knee_[band].load(std::memory_order::relaxed);
                spec_dynamic_[band].updateTK(threshold, knee);
            }
        }
    }

    void Controller::updateSpecResponse() {
        bool channel_needs_update = false;
        for (const auto& band : on_bands_) {
            const auto empty_base_changed = to_update_empty_bases_[band].check();
            const auto target_changed = to_update_empty_targets_[band].check();
            const auto base_changed = to_update_bases_[band] || empty_base_changed;
            if (base_changed || (target_changed && dynamic_on_[band])) {
                auto paras = getEffectiveFilterParameters(emptys_[band], sample_rate_);
                if (pass_scale_on_[band].load(std::memory_order::relaxed)) {
                    auto& filter_type = paras.filter_type;
                    if (filter_type == zldsp::filter::kLowPass) {
                        filter_type = zldsp::filter::kScaledLowPass;
                    } else if (filter_type == zldsp::filter::kHighPass) {
                        filter_type = zldsp::filter::kScaledHighPass;
                    }
                }
                ideal_.setScale(scales_[band].load(std::memory_order::relaxed));
                if (base_changed) {
                    if (c_solo_on_ && c_solo_idx_ == band) {
                        updateSoloFilter<false>(paras);
                    }
                    spec_response_[band].updateBaseResponse(paras, ideal_, ws_);
                    sgc_values_[band] = zldsp::filter::getGainCompensation(paras);
                    const auto lrms = static_cast<size_t>(lrms_[band]);
                    to_update_channel_static_[lrms] = true;
                    channel_needs_update = true;
                }
                if (dynamic_on_[band]) {
                    paras.gain = static_cast<double>(empty_target_gains_[band].load(std::memory_order::relaxed));
                    spec_response_[band].updateDiffResponse(paras, ideal_, ws_);
                    const auto lrms = static_cast<size_t>(lrms_[band]);
                    to_update_channel_smooth_bounds_[lrms] = true;
                    channel_needs_update = true;
                }
            }
            to_update_bases_[band] = false;
        }
        if (c_solo_on_ && filter_status_[c_solo_idx_] == FilterStatus::kBypass
            && to_update_empty_bases_[c_solo_idx_].check()) {
            updateSoloFilter<false>(getEffectiveFilterParameters(emptys_[c_solo_idx_], sample_rate_));
        }
        if (channel_needs_update) {
            to_update_channel_data_.signal();
        }
        to_update_sgc_on_.signal();
    }

    void Controller::updateLRMS() {
        for (auto& data : channel_datas_) {
            data.bands.clear();
            data.dynamic_bands.clear();
        }

        // Bypassed bands can still be auditioned.
        for (size_t band = 0; band < kBandNum; ++band) {
            if (filter_status_[band] == FilterStatus::kOff) {
                continue;
            }
            auto update_channel = [&](const size_t lrms) {
                to_update_channel_static_[lrms] = true;
                if (dynamic_on_[band]) {
                    to_update_channel_smooth_bounds_[lrms] = true;
                }
            };
            const auto lrms = c_main_mono_ ? FilterStereo::kStereo : a_lrms_[band].load(std::memory_order::relaxed);
            if (lrms != lrms_[band]) {
                if (dynamic_on_[band]) {
                    spec_dynamic_[band].reset();
                }
                if (c_solo_on_ && c_solo_idx_ == band) {
                    solo_filter_.reset();
                }
                update_channel(static_cast<size_t>(lrms_[band]));
                update_channel(static_cast<size_t>(lrms));
                lrms_[band] = lrms;
                to_update_channel_data_.signal();
                to_update_sgc_on_.signal();
            }
            if (filter_status_[band] != FilterStatus::kOn) {
                continue;
            }
            channel_datas_[static_cast<size_t>(lrms)].bands.emplace_back(band);
            if (dynamic_on_[band]) {
                channel_datas_[static_cast<size_t>(lrms)].dynamic_bands.emplace_back(band);
            }
        }
    }

    void Controller::updateChannelData() {
        for (size_t chan = 0; chan < 5; ++chan) {
            auto& data = channel_datas_[chan];
            bool channel_changed = false;
            if (to_update_channel_static_[chan]) {
                to_update_channel_static_[chan] = false;
                channel_changed = true;
                auto* HWY_RESTRICT static_ptr = data.static_response.data();
                if (data.bands.empty()) {
                    std::fill_n(static_ptr, num_bin_effective_, 1.0f);
                } else {
                    const auto v_half = hn::Set(d, 0.5f);
                    for (size_t i = 0; i < num_bin_effective_; i += lanes) {
                        auto v = hn::Load(d, spec_response_[data.bands[0]].getBaseResponse().data() + i);
                        for (size_t b = 1; b < data.bands.size(); ++b) {
                            const auto* HWY_RESTRICT base_ptr = spec_response_[data.bands[b]].getBaseResponse().data();
                            v = hn::Add(v, hn::Load(d, base_ptr + i));
                        }
                        hn::Store(hn::Exp(d, hn::Mul(v, v_half)), d, static_ptr + i);
                    }
                }
            }
            if (to_update_channel_smooth_bounds_[chan]) {
                to_update_channel_smooth_bounds_[chan] = false;
                channel_changed = true;
                if (data.dynamic_bands.empty()) {
                    data.dynamic_start_idx = 0;
                    data.dynamic_end_idx = 0;
                } else {
                    size_t min_idx = num_bin_effective_;
                    size_t max_idx = 0;
                    for (const auto band : data.dynamic_bands) {
                        const auto start_idx = spec_response_[band].getDiffStartIdx();
                        const auto size = spec_response_[band].getDiffSize();
                        min_idx = std::min(min_idx, start_idx);
                        max_idx = std::max(max_idx, start_idx + size);
                    }
                    data.require_relative = false;
                    for (const auto band : data.dynamic_bands) {
                        if (dynamic_mode_[band] == DynamicMode::kRelative) {
                            data.require_relative = true;
                            break;
                        }
                    }

                    min_idx = min_idx / lanes * lanes;
                    max_idx = (max_idx + lanes - 1) / lanes * lanes;
                    max_idx = std::min(max_idx, num_bin_effective_);

                    data.dynamic_start_idx = min_idx;
                    data.dynamic_end_idx = max_idx;
                    if (min_idx >= max_idx) {
                        // No dynamic frame will replace the last curve when target and base coincide.
                        auto& buffer = tri_buffers_[chan];
                        auto& shared = buffer.getWriter();
                        shared.dyn_start = 0;
                        shared.dyn_end = 0;
                        buffer.publish();
                    }

                    if (data.require_relative) {
                        min_idx = 0;
                        max_idx = num_bin_effective_;
                    }
                    if (max_idx > min_idx) {
                        data.smooth_bounds = spec_smoother_.cacheRange(min_idx, max_idx - min_idx);
                        data.side_start_idx = data.smooth_bounds.pass1_start / lanes * lanes;
                        data.side_end_idx = std::min((data.smooth_bounds.pass1_end + lanes - 1) / lanes * lanes, num_bin_effective_);
                    } else {
                        data.smooth_bounds = {};
                        data.side_start_idx = 0;
                        data.side_end_idx = 0;
                    }
                }
            }
            if (channel_changed) {
                std::copy_n(data.static_response.data(), num_bin_effective_, data.dynamic_response.data());
                std::ranges::fill(data.delta_response, 1.0f);
            }
        }

        active_route_mask_ = 0;
        delta_route_mask_ = 0;
        for (size_t route = 0; route < channel_datas_.size(); ++route) {
            const auto& data = channel_datas_[route];
            const auto bit = size_t{1} << route;
            if (!data.bands.empty()) {
                active_route_mask_ |= bit;
            }
            if (std::ranges::any_of(data.dynamic_bands, [this](const size_t band) {
                return dynamic_delta_[band];
            })) {
                delta_route_mask_ |= bit;
            }
        }

        const bool dynamic_lr_on = !l_data_.dynamic_bands.empty() || !r_data_.dynamic_bands.empty();
        const bool dynamic_ms_on = !m_data_.dynamic_bands.empty() || !s_data_.dynamic_bands.empty();
        if (dynamic_lr_on && dynamic_ms_on) {
            side_status_ = SideStatus::kLRMS;
        } else if (dynamic_lr_on) {
            side_status_ = SideStatus::kLR;
        } else if (dynamic_ms_on) {
            side_status_ = SideStatus::kMS;
        } else if (!stereo_data_.dynamic_bands.empty()) {
            side_status_ = SideStatus::kLR;
        } else {
            side_status_ = SideStatus::kNotRequired;
        }
    }

    void Controller::updateOutputGain() {
        const auto gain = a_output_gain_.load(std::memory_order::relaxed);
        output_gain_linear_ = zldsp::chore::decibelsToGain(gain);
        output_gain_dsp_.setGainLinear(sgc_gain_linear_ * output_gain_linear_);
    }

    void Controller::handleAsyncUpdate() {
        const auto latency = latency_.load(std::memory_order::seq_cst);
        p_ref_.setLatencySamples(latency);
    }

    void Controller::updateSGC() {
        double sgc_gain_db{0.0};
        for (const size_t& band : on_bands_) {
            if (filter_status_[band] == FilterStatus::kOn) {
                switch (lrms_[band]) {
                case FilterStereo::kStereo: {
                    sgc_gain_db += sgc_values_[band];
                    break;
                }
                case FilterStereo::kLeft:
                case FilterStereo::kRight: {
                    sgc_gain_db += 0.5 * sgc_values_[band];
                    break;
                }
                case FilterStereo::kMid: {
                    sgc_gain_db += 0.9 * sgc_values_[band];
                    break;
                }
                case FilterStereo::kSide: {
                    sgc_gain_db += 0.1 * sgc_values_[band];
                    break;
                }
                }
            }
        }
        sgc_gain_linear_ = static_cast<float>(zldsp::filter::dbToGain(sgc_gain_db));
    }

    template <bool force>
    void Controller::updateSoloFilter(zldsp::filter::FilterParameters paras) {
        switch (paras.filter_type) {
        case zldsp::filter::kPeak:
        case zldsp::filter::kNotch:
        case zldsp::filter::kBandPass: {
            paras.filter_type = zldsp::filter::kBandPass;
            break;
        }
        case zldsp::filter::kAllPass: {
            if (paras.order == 1) {
                paras.q = std::sqrt(2.0f) * 0.5f;
            }
            paras.order = 2;
            paras.filter_type = zldsp::filter::kBandPass;
            break;
        }
        case zldsp::filter::kTiltShelf:
        case zldsp::filter::kFlatTilt:
        case zldsp::filter::kFlatGain: {
            paras.order = 2;
            paras.gain = 0.0;
            paras.filter_type = zldsp::filter::kFlatGain;
            break;
        }
        case zldsp::filter::kLowShelf:
        case zldsp::filter::kScaledHighPass:
        case zldsp::filter::kHighPass: {
            paras.q = std::sqrt(2.0f) * 0.5f;
            paras.filter_type = zldsp::filter::kLowPass;
            break;
        }
        case zldsp::filter::kHighShelf:
        case zldsp::filter::kScaledLowPass:
        case zldsp::filter::kLowPass: {
            paras.q = std::sqrt(2.0f) * 0.5f;
            paras.filter_type = zldsp::filter::kHighPass;
            break;
        }
        }
        if constexpr (force) {
            solo_filter_.forceUpdate(paras);
        } else {
            solo_filter_.updateParas(paras);
        }
    }
}
