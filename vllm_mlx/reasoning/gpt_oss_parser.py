# SPDX-License-Identifier: Apache-2.0
"""GPT-OSS reasoning parser for Harmony channel-based model output."""

from .harmony_parser import HarmonyReasoningParser


class GptOssReasoningParser(HarmonyReasoningParser):
    """GPT-OSS models write Harmony, so one parser serves both names."""
