// Copyright (C) 2026 - zsliu98
// This file is part of ZLSpectrumEqualizer
//
// ZLSpectrumEqualizer is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License Version 3 as published by the Free Software Foundation.
//
// ZLSpectrumEqualizer is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License along with ZLSpectrumEqualizer. If not, see <https://www.gnu.org/licenses/>.

#include "top_panel.hpp"
#include "BinaryData.h"

namespace zlpanel {
    TopPanel::TopPanel(PluginProcessor& p, zlgui::UIState& base,
                       const multilingual::TooltipHelper& tooltip_helper) :
        p_ref_(p), base_(base), updater_(),
        logo_panel_(p, base, tooltip_helper),
        output_label_(p, base, tooltip_helper),
        analyzer_label_(p, base, tooltip_helper),
        spec_setting_label_(p, base, tooltip_helper),
        preset_button_(base.gui,
                       juce::Drawable::createFromImageData(
                           BinaryData::collections_bookmark_svg, BinaryData::collections_bookmark_svgSize),
                       false, tooltip_helper.getToolTipText(multilingual::kPresetOpen)),
        bypass_button_(base.gui,
                       juce::Drawable::createFromImageData(BinaryData::bypass_svg, BinaryData::bypass_svgSize),
                       true, tooltip_helper.getToolTipText(multilingual::kBypass)),
        bypass_attach_(bypass_button_.getButton(), p.parameters_, zlp::PBypass::kID, updater_),
        ext_button_(base.gui,
                    juce::Drawable::createFromImageData(
                        BinaryData::external_side_svg, BinaryData::external_side_svgSize),
                    true, tooltip_helper.getToolTipText(multilingual::kExternalSideChain)),
        ext_attach_(ext_button_.getButton(), p.parameters_, zlp::PExtSide::kID, updater_) {
        addAndMakeVisible(logo_panel_);

        addAndMakeVisible(output_label_);

        addAndMakeVisible(analyzer_label_);

        addAndMakeVisible(spec_setting_label_);

        bypass_button_.setImageAlpha(1.f, 1.f, .5f, .75f);
        addAndMakeVisible(bypass_button_);

        preset_button_.setImageAlpha(.5f, .75f);
        preset_button_.getButton().setTitle("Open preset browser");
        preset_button_.getButton().onClick = [this]() {
            const auto preset_open = static_cast<float>(base_.getPanelProperty(zlgui::PanelSettingIdx::kPresetBrowser));
            base_.setPanelProperty(zlgui::PanelSettingIdx::kPresetBrowser, preset_open < .5f ? 1.f : 0.f);
        };
        addAndMakeVisible(preset_button_);

        ext_button_.getButton().onClick = [this]() {
            if (ext_button_.getToggleState()) {
                auto* para = p_ref_.parameters_NA_.getParameter(zlstate::PFFTSideON::kID);
                updateValue(para, 1.f);
            }
        };
        ext_button_.setImageAlpha(.5f, .75f, 1.f, 1.f);
        addAndMakeVisible(ext_button_);

        setInterceptsMouseClicks(false, true);
    }

    void TopPanel::paint(juce::Graphics& g) {
        const auto bound = getLocalBounds().toFloat();
        juce::ColourGradient gradient;
        gradient.point1 = bound.getTopLeft();
        gradient.point2 = bound.getBottomLeft();
        gradient.addColour(0.0, base_.gui.getBackgroundColour().withAlpha(1.f));
        gradient.addColour(1.0, juce::Colours::transparentBlack);
        g.setGradientFill(gradient);
        g.fillRect(bound);

        const auto scale_bound = bound.withLeft(bound.getRight() - scale_gradient_width_);
        const juce::ColourGradient scale_gradient(base_.gui.getBackgroundColour().withAlpha(0.f),
                                                  scale_bound.getTopLeft(),
                                                  base_.gui.getBackgroundColour().withAlpha(1.f),
                                                  scale_bound.getTopRight(), false);
        g.setGradientFill(scale_gradient);
        g.fillRect(scale_bound);
    }

    void TopPanel::setScaleGradientWidth(const float width) {
        if (!juce::exactlyEqual(scale_gradient_width_, width)) {
            scale_gradient_width_ = width;
            repaint();
        }
    }

    int TopPanel::getIdealHeight() const {
        const auto font_size = base_.gui.getFontSize();
        return getTopPanelHeight(font_size);
    }

    int TopPanel::getOutputLabelX() const {
        const auto font_size = base_.gui.getFontSize();
        const auto padding = getPaddingSize(font_size);
        const auto button_size = getTopPanelHeight(font_size) - 2 * (padding / 2);
        const auto label_right = getWidth() - padding / 2 - button_size - padding - button_size;
        return label_right - output_label_.getIdealWidth();
    }

    void TopPanel::resized() {
        const auto font_size = base_.gui.getFontSize();
        const auto padding = getPaddingSize(font_size);
        const auto slider_width = getSliderWidth(font_size);

        auto bound = getLocalBounds();
        bound.reduce(padding / 2, padding / 2);

        logo_panel_.setBounds(bound.removeFromLeft(bound.getHeight() * 2 + padding));
        bound.removeFromLeft(padding);

        bypass_button_.setBounds(bound.removeFromRight(bound.getHeight()));
        bound.removeFromRight(padding);
        ext_button_.setBounds(bound.removeFromRight(bound.getHeight()));
        {
            const auto left_pad = bound.getX();
            const auto t_width = 6 * padding + 3 * (slider_width / 2) - left_pad;
            bound.removeFromLeft(padding);
            preset_button_.setBounds(bound.removeFromLeft(bound.getHeight()));
            preset_button_.getButton().setEdgeIndent(static_cast<int>(std::round(font_size * .15f)));
            bound.removeFromLeft(padding);
            analyzer_label_.setBounds(bound.getX(), 0, t_width, getHeight());
            bound.removeFromLeft(t_width);
        }
        {
            const auto output_x = getOutputLabelX();
            output_label_.setBounds(output_x, 0, bound.getRight() - output_x, getHeight());
            bound.setRight(output_x);
        }
        {
            auto t_bound = getLocalBounds();
            const auto t1 = bound.getX() - t_bound.getX();
            const auto t2 = t_bound.getRight() - bound.getRight();
            t_bound.reduce(std::max(t1, t2), padding / 2);
            spec_setting_label_.setBounds(t_bound);
        }
    }

    void TopPanel::repaintCallbackSlow() {
        output_label_.repaintCallbackSlow();
        spec_setting_label_.repaintCallbackSlow();
        updater_.updateComponents();
    }
}
