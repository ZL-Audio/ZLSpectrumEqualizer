// Copyright (C) 2026 - zsliu98
// This file is part of ZLSpectrumEqualizer
//
// ZLSpectrumEqualizer is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License Version 3 as published by the Free Software Foundation.
//
// ZLSpectrumEqualizer is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License along with ZLSpectrumEqualizer. If not, see <https://www.gnu.org/licenses/>.

#include "PluginProcessor.hpp"

#include <numbers>

#include "PluginEditor.hpp"

namespace {
    juce::ValueTree copyWithType(const juce::ValueTree& source, const juce::Identifier& type) {
        if (!source.isValid()) {
            return {};
        }

        juce::ValueTree result(type);
        result.copyPropertiesAndChildrenFrom(source, nullptr);
        return result;
    }

    juce::ValueTree getChildWithLegacyFallback(const juce::ValueTree& parent,
                                               const juce::Identifier& type,
                                               const juce::Identifier& legacy_type) {
        const auto child = parent.getChildWithName(type);
        return child.isValid() ? child : parent.getChildWithName(legacy_type);
    }
}

//==============================================================================
PluginProcessor::PluginProcessor() :
    AudioProcessor(BusesProperties()
        .withInput("Input", juce::AudioChannelSet::stereo(), true)
        .withInput("Aux", juce::AudioChannelSet::stereo(), true)
        .withOutput("Output", juce::AudioChannelSet::stereo(), true)
        ),
    dummy_processor_(),
    parameters_(*this, nullptr,
                juce::Identifier(zlstate::schema::kParameterState),
                zlp::getParameterLayout()),
    parameters_NA_(dummy_processor_, nullptr,
                   juce::Identifier(zlstate::schema::kNonAutomatableState),
                   zlstate::getNAParameterLayout()),
    controller_(*this),
    ext_side_(*parameters_.getRawParameterValue(zlp::PExtSide::kID)),
    bypass_(*parameters_.getRawParameterValue(zlp::PBypass::kID)) {
    for (size_t i = 0; i < zlp::kBandNum; ++i) {
        filter_attachments_[i] = std::make_unique<zlp::FilterAttach>(*this, parameters_, controller_, i);
        filter_dynamic_attachments_[i] = std::make_unique<zlp::FilterDynamicAttach>(*this, parameters_, controller_, i);
    }
    chore_attach_ = std::make_unique<zlp::ChoreAttach>(*this, parameters_, controller_);
}

PluginProcessor::~PluginProcessor() = default;

const juce::String PluginProcessor::getName() const {
    return JucePlugin_Name;
}

bool PluginProcessor::acceptsMidi() const {
    return false;
}

bool PluginProcessor::producesMidi() const {
    return false;
}

bool PluginProcessor::isMidiEffect() const {
    return false;
}

double PluginProcessor::getTailLengthSeconds() const {
    return 0.0;
}

int PluginProcessor::getNumPrograms() {
    return 1;
}

int PluginProcessor::getCurrentProgram() {
    return 0;
}

void PluginProcessor::setCurrentProgram(int) {
}

const juce::String PluginProcessor::getProgramName(int) {
    return "Default";
}

void PluginProcessor::changeProgramName(int, const juce::String&) {
}

void PluginProcessor::prepareToPlay(const double sample_rate, const int samples_per_block) {
    juce::ignoreUnused(samples_per_block);
    processorLayoutsChanged();
    const juce::PluginHostType hostType;
    update_channel_layout_per_call_ = hostType.isMaschine();
    has_processed_.store(false, std::memory_order::relaxed);
    controller_.prepare(sample_rate, kMaxChunkSize);
    if (controller_.isPrepared()) {
        sample_rate_.store(sample_rate, std::memory_order::relaxed);
    }
}

void PluginProcessor::releaseResources() {
    has_processed_.store(false, std::memory_order::relaxed);
}

bool PluginProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    if (layouts.getMainInputChannelSet() == juce::AudioChannelSet::stereo() &&
        layouts.getMainOutputChannelSet() == juce::AudioChannelSet::stereo() &&
        (layouts.getChannelSet(true, 1).isDisabled() ||
            layouts.getChannelSet(true, 1) == juce::AudioChannelSet::mono() ||
            layouts.getChannelSet(true, 1) == juce::AudioChannelSet::stereo())) {
        return true;
    }
    if (layouts.getMainInputChannelSet() == juce::AudioChannelSet::mono() &&
        layouts.getMainOutputChannelSet() == juce::AudioChannelSet::mono() &&
        (layouts.getChannelSet(true, 1).isDisabled() ||
            layouts.getChannelSet(true, 1) == juce::AudioChannelSet::mono() ||
            layouts.getChannelSet(true, 1) == juce::AudioChannelSet::stereo())) {
        return true;
    }
    return false;
}

void PluginProcessor::processBlock(juce::AudioBuffer<float>& buffer,
                                   juce::MidiBuffer&) {
    const auto bypass = bypass_.load(std::memory_order::relaxed) > .5f;
    processBlockInternal(buffer, bypass);
}

void PluginProcessor::processBlockBypassed(juce::AudioBuffer<float>& buffer,
                                           juce::MidiBuffer&) {
    processBlockInternal(buffer, true);
}


bool PluginProcessor::hasEditor() const {
    return true;
}

juce::AudioProcessorEditor* PluginProcessor::createEditor() {
    return new PluginEditor(*this);
}

void PluginProcessor::getStateInformation(juce::MemoryBlock& dest_data) {
    auto temp_tree = juce::ValueTree(zlstate::schema::kProcessorState);
    temp_tree.appendChild(parameters_.copyState(), nullptr);
    temp_tree.appendChild(parameters_NA_.copyState(), nullptr);
    const std::unique_ptr<juce::XmlElement> xml(temp_tree.createXml());
    copyXmlToBinary(*xml, dest_data);
}

void PluginProcessor::setStateInformation(const void* data, const int size_in_bytes) {
    std::unique_ptr<juce::XmlElement> xml_state(getXmlFromBinary(data, size_in_bytes));
    if (xml_state == nullptr ||
        (!xml_state->hasTagName(zlstate::schema::kProcessorState) &&
            !xml_state->hasTagName(zlstate::schema::legacy::kProcessorState))) {
        return;
    }

    const auto temp_tree = juce::ValueTree::fromXml(*xml_state);
    const auto parameter_state = getChildWithLegacyFallback(
        temp_tree,
        juce::Identifier(zlstate::schema::kParameterState),
        juce::Identifier(zlstate::schema::legacy::kParameterState));
    const auto non_automatable_state = getChildWithLegacyFallback(
        temp_tree,
        juce::Identifier(zlstate::schema::kNonAutomatableState),
        juce::Identifier(zlstate::schema::legacy::kNonAutomatableState));
    if (!parameter_state.isValid() || !non_automatable_state.isValid()) {
        return;
    }

    parameters_.replaceState(copyWithType(parameter_state,
                                          juce::Identifier(zlstate::schema::kParameterState)));
    parameters_NA_.replaceState(copyWithType(non_automatable_state,
                                             juce::Identifier(zlstate::schema::kNonAutomatableState)));
    if (!has_processed_.load(std::memory_order::relaxed) || isSuspended() || isNonRealtime()) {
        controller_.preparePendingFFTForStoppedRestore();
    }
}

void PluginProcessor::processorLayoutsChanged() {
    const auto main = getMainBusNumInputChannels();
    const auto aux = getChannelCountOfBus(true, 1);
    static constexpr ChannelLayout layouts[2][3] = {
        {kMain1Aux0, kMain1Aux1, kMain1Aux2},
        {kMain2Aux0, kMain2Aux1, kMain2Aux2}
    };
    const auto layout = main >= 1 && main <= 2 && aux >= 0 && aux <= 2 ? layouts[main - 1][aux] : kInvalid;
    channel_layout_.store(layout, std::memory_order::relaxed);
}

void PluginProcessor::processBlockInternal(juce::AudioBuffer<float>& buffer, const bool bypass) {
    juce::ScopedNoDenormals no_denormals;
    if (buffer.getNumSamples() <= 0) {
        return;
    }
    if (!has_processed_.load(std::memory_order::relaxed)) {
        if (!controller_.isPrepared()) {
            return;
        }
        has_processed_.store(true, std::memory_order::relaxed);
    }
    if (update_channel_layout_per_call_) {
        processorLayoutsChanged();
    }
    const auto routing = getInputRouting();
    const auto mono = routing.monoInputs();
    const int main_channels = mono.main ? 1 : 2;
    if (routing.layout == kInvalid || buffer.getNumChannels() < main_channels) {
        return;
    }
    const bool has_aux = routing.external_side && routing.layout != kMain1Aux0 && routing.layout != kMain2Aux0
        && buffer.getNumChannels() >= main_channels + (mono.side ? 1 : 2);
    controller_.prepareBuffer(mono.main, mono.side, routing.external_side);

    // Keep the audio thread's writable mono scratch bounded even if the host exceeds its block estimate.
    const auto total_samples = static_cast<size_t>(buffer.getNumSamples());
    for (size_t start = 0; start < total_samples; start += kMaxChunkSize) {
        const auto num_samples = std::min(kMaxChunkSize, total_samples - start);
        const auto offset = static_cast<int>(start);
        std::array<float*, 4> pointers{};
        pointers[0] = buffer.getWritePointer(0, offset);
        if (mono.main) {
            pointers[1] = dummy_main_.data();
            zldsp::vector::copy(pointers[1], pointers[0], num_samples);
        } else {
            pointers[1] = buffer.getWritePointer(1, offset);
        }
        if (has_aux) {
            pointers[2] = buffer.getWritePointer(main_channels, offset);
            pointers[3] = mono.side ? pointers[2] : buffer.getWritePointer(main_channels + 1, offset);
        }
        controller_.process(pointers, num_samples, bypass);
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
    return new PluginProcessor();
}
