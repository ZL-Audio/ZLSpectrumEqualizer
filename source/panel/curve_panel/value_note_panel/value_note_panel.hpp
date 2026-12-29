// Copyright (C) 2026 - zsliu98
// This file is part of ZLSpectrumEqualizer
//
// ZLSpectrumEqualizer is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License Version 3 as published by the Free Software Foundation.
//
// ZLSpectrumEqualizer is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License along with ZLSpectrumEqualizer. If not, see <https://www.gnu.org/licenses/>.

#pragma once

#include "../../../state/ui_state.hpp"

namespace zlpanel {
    class ValueNotePanel final : public juce::Component {
    public:
        enum class Mode { kNote, kFrequencyGain, kFrequencyNote };

        explicit ValueNotePanel(zlgui::UIState& base);

        void paint(juce::Graphics& g) override;

        void resized() override;

        /**
         * update the cursor readout and retain the values for style changes
         * @param mode values to display
         * @param frequency frequency in hz
         * @param gain gain in db
         * @param note midi note number, or -1 if unavailable
         */
        void setValues(Mode mode, double frequency, float gain, int note);

    private:
        zlgui::UIState& base_;
        Mode mode_{Mode::kNote};
        double frequency_{0.};
        float gain_{0.f};
        int note_{-1};
        juce::String first_text_, second_text_;
        juce::ColourGradient gradient_;

        void updateText();

        void lookAndFeelChanged() override;
    };
}
