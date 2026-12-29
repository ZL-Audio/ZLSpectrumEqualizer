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

#include "../../../PluginProcessor.hpp"
#include "../../../gui/attachment/button_attachment.hpp"
#include "../../../gui/attachment/combobox_attachment.hpp"
#include "../../../gui/attachment/component_updater.hpp"
#include "../../../gui/attachment/slider_attachment.hpp"
#include "../../../gui/button/click_button/click_button.hpp"
#include "../../../gui/combobox/compact_combobox/compact_combobox.hpp"
#include "../../../gui/label/name_look_and_feel.hpp"
#include "../../../gui/slider/two_value_rotary_slider/two_value_rotary_slider.hpp"
#include "../../helper/helper.hpp"
#include "../../multilingual/tooltip_helper.hpp"
#include "../../background/panel_background.hpp"

namespace zlpanel {
    class OutputPanel final : public juce::Component,
                              private juce::ValueTree::Listener {
    public:
        explicit OutputPanel(PluginProcessor& p, zlgui::UIState& base,
                             const multilingual::TooltipHelper& tooltip_helper);

        ~OutputPanel() override;

        int getIdealWidth() const;

        int getIdealHeight() const;

        void resized() override;

        void lookAndFeelChanged() override;

        void repaintCallBackSlow();

        void setMono(const bool mono) {
            combobox_helper::setMono(stereo_box_, mono_icon_, mono);
        }

    private:
        PluginProcessor& p_ref_;
        zlgui::UIState& base_;
        zlgui::attachment::ComponentUpdater updater_;

        PanelBackground control_background_;

        zlgui::label::NameLookAndFeel name_laf_;
        juce::Label gain_label_;
        juce::Label scale_label_;

        zlgui::slider::TwoValueRotarySlider<false, false, false> gain_slider_;
        zlgui::attachment::SliderAttachment<true> gain_attach_;

        zlgui::slider::TwoValueRotarySlider<false, false, false> scale_slider_;
        zlgui::attachment::SliderAttachment<true> scale_attach_;

        zlgui::button::ClickButton sgc_button_;
        zlgui::attachment::ButtonAttachment<true> sgc_attach_;

        zlgui::button::ClickButton lm_button_;

        zlgui::combobox::CompactCombobox stereo_box_;
        juce::DrawableComponent mono_icon_;
        zlgui::attachment::ComboBoxAttachment<true> stereo_attach_;

        void valueTreePropertyChanged(juce::ValueTree&, const juce::Identifier& property) override;
    };
}
