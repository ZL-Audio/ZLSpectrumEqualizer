// Copyright (C) 2026 - zsliu98
// This file is part of ZLSpectrumEqualizer
//
// ZLSpectrumEqualizer is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License Version 3 as published by the Free Software Foundation.
//
// ZLSpectrumEqualizer is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License along with ZLSpectrumEqualizer. If not, see <https://www.gnu.org/licenses/>.

#include "control_panel.hpp"

namespace zlpanel {
    ControlPanel::ControlPanel(PluginProcessor& p, zlgui::UIState& base,
                               const multilingual::TooltipHelper& tooltip_helper) :
        base_(base),
        left_control_panel_(p, base, tooltip_helper),
        right_control_panel_(p, base, tooltip_helper) {
        addChildComponent(mouse_event_eater_);

        left_control_panel_.setBufferedToImage(true);
        addChildComponent(left_control_panel_);

        right_control_panel_.setBufferedToImage(true);
        addChildComponent(right_control_panel_);

        setInterceptsMouseClicks(false, true);
    }

    ControlPanel::~ControlPanel() = default;

    int ControlPanel::getIdealWidth() const {
        return left_control_panel_.getIdealWidth() + right_control_panel_.getIdealWidth();
    }

    int ControlPanel::getIdealHeight() const {
        const auto font_size = base_.gui.getFontSize();
        const auto box_height = getBoxHeight(font_size);
        const auto button_height = getButtonSize(font_size);
        const auto padding = getPaddingSize(font_size);

        return 3 * box_height + button_height + 5 * padding;
    }

    void ControlPanel::resized() {
        const auto font_size = base_.gui.getFontSize();
        auto bound = getLocalBounds();
        const auto padding = getPaddingSize(font_size);

        const auto left_width = left_control_panel_.getIdealWidth();
        center_bound_ = bound.withSizeKeepingCentre(left_width, bound.getHeight());
        mouse_center_bound_ = center_bound_.reduced(padding);
        mouse_full_bound_ = bound.reduced(padding);
        left_bound_ = bound.removeFromLeft(left_width);
        right_control_panel_.setBounds(bound);

        changeLeftRightBound(right_control_panel_.isVisible());
    }

    void ControlPanel::repaintCallBack() {
    }

    void ControlPanel::repaintCallBackSlow() {
        if (left_control_panel_.isVisible()) {
            left_control_panel_.repaintCallBackSlow();
            const auto dynamic_active = left_control_panel_.isDynamicActive();
            if (right_control_panel_.isVisible() != dynamic_active) {
                changeLeftRightBound(dynamic_active);
            }
            right_control_panel_.repaintCallBackSlow();
        }
    }

    void ControlPanel::updateBand() {
        const auto selected = base_.getSelectedBand() < zlp::kBandNum;
        mouse_event_eater_.setVisible(selected);
        left_control_panel_.setVisible(selected);
        if (selected) {
            left_control_panel_.updateBand();
            right_control_panel_.updateBand();
        } else {
            changeLeftRightBound(false);
        }
        repaintCallBackSlow();
    }

    void ControlPanel::updateSampleRate(const double sample_rate) {
        const auto freq_max = freq_helper::getSliderMax(sample_rate);
        left_control_panel_.updateFreqMax(freq_max);
    }

    void ControlPanel::changeLeftRightBound(const bool dynamic_on) {
        mouse_event_eater_.setBounds(dynamic_on ? mouse_full_bound_ : mouse_center_bound_);
        left_control_panel_.setBounds(dynamic_on ? left_bound_ : center_bound_);
        right_control_panel_.setVisible(dynamic_on);
    }
}
