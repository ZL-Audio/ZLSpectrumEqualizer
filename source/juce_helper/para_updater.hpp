// Copyright (C) 2026 - zsliu98
// This file is part of ZLSpectrumEqualizer
//
// ZLSpectrumEqualizer is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License Version 3 as published by the Free Software Foundation.
//
// ZLSpectrumEqualizer is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License along with ZLSpectrumEqualizer. If not, see <https://www.gnu.org/licenses/>.

#pragma once

#include <atomic>
#include <string>

#include <juce_audio_processors/juce_audio_processors.h>

namespace zljuce {
    /**
     * update a parameter on the message thread
     */
    class ParaUpdater final : private juce::AsyncUpdater {
    public:
        explicit ParaUpdater(const juce::AudioProcessorValueTreeState& parameter,
                             const std::string& parameter_idx) {
            para_ = parameter.getParameter(parameter_idx);
        }

        /** deliver the latest unnormalized value on the message thread */
        void update(const float para_value) {
            if (juce::MessageManager::existsAndIsCurrentThread()) {
                cancelPendingUpdate();
                updateSync(para_value);
                return;
            }
            value_.store(para_value, std::memory_order::relaxed);
            triggerAsyncUpdate();
        }

        /** send a single change gesture immediately from the message thread */
        void updateSync(const float para_value) const {
            para_->beginChangeGesture();
            para_->setValueNotifyingHost(para_->convertTo0to1(para_value));
            para_->endChangeGesture();
        }

        juce::RangedAudioParameter* getPara() const { return para_; }

    private:
        juce::RangedAudioParameter* para_;
        std::atomic<float> value_{};

        void handleAsyncUpdate() override {
            updateSync(value_.load(std::memory_order::relaxed));
        }
    };
}
