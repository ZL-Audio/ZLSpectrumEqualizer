// Copyright (C) 2026 - zsliu98
// This file is part of ZLSpectrumEqualizer
//
// ZLSpectrumEqualizer is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License Version 3 as published by the Free Software Foundation.
//
// ZLSpectrumEqualizer is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License along with ZLSpectrumEqualizer. If not, see <https://www.gnu.org/licenses/>.

#pragma once

#include "../../gui/interface_definitions.hpp"
#include "../../gui/slider/value_to_text/value_to_text.hpp"

namespace zlpanel::value_format {
    using zlgui::ValueToText;
    using Kilo = ValueToText::KiloMode;

    /** normal and compact numeric formats for a control and its readouts */
    struct ValueFormat {
        ValueToText normal, compact;

        /** @return the numeric formatter for the selected style */
        [[nodiscard]] const ValueToText& get(const zlgui::ValueStyle style) const noexcept {
            return style == zlgui::ValueStyle::kNormal ? normal : compact;
        }

        /** apply the selected style and refresh the slider's cached text */
        template <typename Slider>
        void applyTo(Slider& slider, const zlgui::ValueStyle style) const {
            slider.setValueToText(get(style));
            slider.visibilityChanged();
        }
    };

    // decimals for values below 10, 100, 1k, 10k, 100k and above
    inline const ValueToText kFull{Kilo::k10K, {3, 2, 1, 0, 1, 0}};
    inline const ValueToText kMedium{Kilo::k10K, {2, 2, 1, 0, 1, 0}};
    inline const ValueToText kShort{Kilo::k10K, {2, 1, 0, 0, 1, 0}};
    inline const ValueToText kLevel{Kilo::k10K, {1, 1, 0, 0, 1, 0}};

    inline const ValueFormat kDefault{kFull, kFull};

    // band
    inline const ValueFormat kFrequency{kFull, kShort};
    inline const ValueFormat kGain{kMedium, kLevel};
    inline const ValueFormat kPassScale{kFull, kShort};
    inline const ValueFormat kQ{kFull, kShort};

    // dynamics
    inline const ValueFormat kAbsoluteThreshold{kMedium, kLevel};
    inline const ValueFormat kBandThreshold{kMedium, kLevel};
    inline const ValueFormat kRelativeThreshold{kMedium, kLevel};
    inline const ValueFormat kKneeWidth{kMedium, kLevel};
    inline const ValueFormat kAttack{kMedium, kShort};
    inline const ValueFormat kRelease{kMedium, kShort};

    // spectrum
    inline const ValueFormat kSpecTilt{kMedium, kLevel};
    inline const ValueFormat kSpecGate{kMedium, kLevel};
    inline const auto& kSpecSkew = kDefault;
    inline const auto& kSpecSmooth = kDefault;

    // output and analyzer
    inline const ValueFormat kOutputGain{kMedium, kLevel};
    inline const auto& kGainScale = kDefault;
    inline const auto& kCollisionStrength = kDefault;
}
