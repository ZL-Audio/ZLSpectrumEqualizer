// Copyright (C) 2026 - zsliu98
// This file is part of ZLSpectrumEqualizer
//
// ZLSpectrumEqualizer is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License Version 3 as published by the Free Software Foundation.
//
// ZLSpectrumEqualizer is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License along with ZLSpectrumEqualizer. If not, see <https://www.gnu.org/licenses/>.

#pragma once

#include "../../state/ui_state.hpp"

#include "../../PluginProcessor.hpp"
#include "../../gui/attachment/button_attachment.hpp"
#include "../../gui/attachment/combobox_attachment.hpp"
#include "../../gui/attachment/component_updater.hpp"
#include "../../gui/attachment/slider_attachment.hpp"
#include "../../gui/button/click_button/click_button.hpp"
#include "../../gui/combobox/compact_combobox/compact_combobox.hpp"
#include "../../gui/slider/compact_linear_slider/compact_linear_slider.hpp"
#include "../helper/helper.hpp"
#include "../multilingual/tooltip_helper.hpp"

namespace zlpanel {
    class SpecSettingLabel final : public juce::Component {
    public:
        explicit SpecSettingLabel(PluginProcessor& p, zlgui::UIState& base,
                                  const multilingual::TooltipHelper& tooltip_helper);

        ~SpecSettingLabel() override;

        void resized() override;

        void lookAndFeelChanged() override;

        void repaintCallbackSlow();

    private:
        zlgui::UIState& base_;
        zlgui::attachment::ComponentUpdater updater_;

        zlgui::combobox::CompactCombobox resolution_box_;
        zlgui::attachment::ComboBoxAttachment<true> resolution_attach_;

        zlgui::combobox::CompactCombobox smooth_type_box_;
        zlgui::attachment::ComboBoxAttachment<true> smooth_type_attach_;
        zlgui::slider::CompactLinearSlider<false, false, false> smooth_slider_;
        zlgui::attachment::SliderAttachment<true> smooth_attach_;

        zlgui::button::ClickButton setting_button_;
        zlgui::attachment::ButtonAttachment<true> setting_attach_;

        void setComponentsAlpha(float alpha);
    };
}
