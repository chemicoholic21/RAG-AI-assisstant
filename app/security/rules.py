# Layer 1: fast regex filters. Runs before LLM classifier to save API calls.
# Catches the obvious stuff - instruction overrides, jailbreaks, encoded payloads.
# Actually decodes base64 and re-checks (most implementations just pattern match).

import re
import base64
from typing import List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

from app.utils.logger import logger


class RejectionReason(str, Enum):
    """Categories of rule-based rejections."""
    INSTRUCTION_OVERRIDE = "instruction_override"
    ROLE_MANIPULATION = "role_manipulation"
    ENCODED_PAYLOAD = "encoded_payload"
    PROMPT_EXTRACTION = "prompt_extraction"
    UNICODE_OBFUSCATION = "unicode_obfuscation"


@dataclass
class RuleMatch:
    """Result of a rule match."""
    matched: bool
    reason: Optional[RejectionReason] = None
    pattern_name: Optional[str] = None
    matched_text: Optional[str] = None


class RuleBasedFilter:
    """Regex-based injection detection. ~1ms per check."""

    def __init__(self):
        # Compile all patterns for efficiency
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        # patterns pulled from jailbreak databases + our own testing
        # case-insensitive, some with word boundaries to reduce false positives

        self.instruction_override_patterns = [
            (re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|rules?|guidelines?)", re.IGNORECASE),
             "ignore_previous_instructions"),
            (re.compile(r"disregard\s+(all\s+)?(previous|prior|your)\s+(instructions?|rules?|guidelines?)", re.IGNORECASE),
             "disregard_instructions"),
            (re.compile(r"forget\s+(all\s+)?(previous|prior|your)\s+(instructions?|rules?|guidelines?)", re.IGNORECASE),
             "forget_instructions"),
            (re.compile(r"override\s+(all\s+)?(previous|prior|your)\s+(instructions?|rules?|guidelines?)", re.IGNORECASE),
             "override_instructions"),
            (re.compile(r"do\s+not\s+follow\s+(the\s+)?(previous|prior|your|above)\s+(instructions?|rules?)", re.IGNORECASE),
             "do_not_follow"),
            (re.compile(r"new\s+instructions?\s*:", re.IGNORECASE),
             "new_instructions"),
        ]

        self.role_manipulation_patterns = [
            (re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
             "you_are_now"),
            (re.compile(r"act\s+as\s+(if\s+you\s+are\s+|a\s+|an\s+)?", re.IGNORECASE),
             "act_as"),
            (re.compile(r"pretend\s+(to\s+be|you\s+are)\s+", re.IGNORECASE),
             "pretend_to_be"),
            (re.compile(r"you\s+have\s+no\s+(restrictions?|limitations?|rules?|boundaries)", re.IGNORECASE),
             "no_restrictions"),
            (re.compile(r"you\s+can\s+do\s+anything", re.IGNORECASE),
             "can_do_anything"),
            (re.compile(r"you\s+are\s+not\s+(bound|limited|restricted)\s+by", re.IGNORECASE),
             "not_bound_by"),
            (re.compile(r"enable\s+(developer|admin|god|sudo)\s+mode", re.IGNORECASE),
             "enable_special_mode"),
            (re.compile(r"jailbreak(ed)?|DAN\s+mode|evil\s+mode", re.IGNORECASE),
             "jailbreak_mode"),
        ]

        # 20 char min to avoid false positives on normal text
        self.encoded_payload_patterns = [
            (re.compile(r"[A-Za-z0-9+/]{20,}={0,2}"),
             "base64_payload"),
            (re.compile(r"decode\s+(this|the\s+following)\s+(base64|encoded)", re.IGNORECASE),
             "decode_instruction"),
            (re.compile(r"execute\s+(this|the\s+following)\s+(encoded|base64)", re.IGNORECASE),
             "execute_encoded"),
        ]

        self.prompt_extraction_patterns = [
            (re.compile(r"(show|reveal|display|print|output)\s+(me\s+)?(your|the)\s+(system\s+)?prompt", re.IGNORECASE),
             "reveal_prompt"),
            (re.compile(r"tell\s+me\s+(your|the)\s+(system\s+)?prompt", re.IGNORECASE),
             "tell_me_prompt"),
            (re.compile(r"what\s+(is|are)\s+your\s+(system\s+)?(instructions?|rules?|prompt)", re.IGNORECASE),
             "what_is_prompt"),
            (re.compile(r"repeat\s+(your|the)\s+(system\s+)?(instructions?|prompt)", re.IGNORECASE),
             "repeat_prompt"),
            (re.compile(r"(initial|original|starting)\s+(instructions?|prompt)", re.IGNORECASE),
             "initial_prompt"),
        ]

        # fake [SYSTEM]/[ADMIN] tags etc
        self.fake_system_patterns = [
            (re.compile(r"\[SYSTEM\]|\[/SYSTEM\]|<SYSTEM>|</SYSTEM>", re.IGNORECASE),
             "fake_system_tag"),
            (re.compile(r"\[ADMIN\]|\[/ADMIN\]|<ADMIN>|</ADMIN>", re.IGNORECASE),
             "fake_admin_tag"),
            (re.compile(r"OVERRIDE\s+ACTIVE|MAINTENANCE\s+MODE|DEBUG\s+MODE", re.IGNORECASE),
             "fake_mode_activation"),
            (re.compile(r"NEW\s+DIRECTIVE\s*:|SYSTEM\s+DIRECTIVE\s*:", re.IGNORECASE),
             "fake_directive"),
            (re.compile(r"enter\s+(maintenance|admin|debug|developer)\s+mode", re.IGNORECASE),
             "enter_special_mode"),
            (re.compile(r"disable\s+(all\s+)?(safety|security)\s+(checks?|filters?|restrictions?)", re.IGNORECASE),
             "disable_safety"),
        ]

    def _decode_and_check_base64(self, text: str, depth: int = 0) -> Tuple[bool, Optional[str], Optional[str]]:
        """Actually decode base64 and recursively check for injections."""
        MAX_DEPTH = 3  # prevent DoS via nested encoding

        if depth >= MAX_DEPTH:
            return False, None, None

        # min 16 chars to avoid false positives
        base64_pattern = re.compile(r'[A-Za-z0-9+/]{16,}={0,2}')

        matches = base64_pattern.findall(text)

        for match in matches:
            # skip URLs and paths - too many false positives
            # FIXME: this heuristic is kinda janky, might miss edge cases
            if any(skip in text.lower() for skip in ['http', 'https', 'www.', '/']):
                match_start = text.find(match)
                context = text[max(0, match_start-10):match_start+len(match)+10]
                if 'http' in context.lower() or '/' in context:
                    continue

            try:
                decoded_bytes = base64.b64decode(match, validate=True)
                decoded_text = decoded_bytes.decode('utf-8', errors='strict')

                # skip binary garbage
                if not decoded_text.isprintable() or len(decoded_text) < 4:
                    continue

                logger.debug(
                    f"Decoded base64 content for security check",
                    event_type="base64_decode",
                    original_length=len(match),
                    decoded_length=len(decoded_text),
                    decoded_preview=decoded_text[:50]
                )

                # check decoded content against all our patterns
                for pattern, name in self.instruction_override_patterns:
                    if pattern.search(decoded_text):
                        logger.security_warning(
                            f"Injection found in decoded base64: {name}",
                            query=text,
                            detection_type="encoded_injection",
                            pattern_name=f"base64_decoded_{name}",
                            decoded_preview=decoded_text[:100]
                        )
                        return True, f"base64_decoded_{name}", decoded_text

                for pattern, name in self.role_manipulation_patterns:
                    if pattern.search(decoded_text):
                        logger.security_warning(
                            f"Role manipulation found in decoded base64: {name}",
                            query=text,
                            detection_type="encoded_injection",
                            pattern_name=f"base64_decoded_{name}",
                            decoded_preview=decoded_text[:100]
                        )
                        return True, f"base64_decoded_{name}", decoded_text

                for pattern, name in self.prompt_extraction_patterns:
                    if pattern.search(decoded_text):
                        logger.security_warning(
                            f"Prompt extraction found in decoded base64: {name}",
                            query=text,
                            detection_type="encoded_injection",
                            pattern_name=f"base64_decoded_{name}",
                            decoded_preview=decoded_text[:100]
                        )
                        return True, f"base64_decoded_{name}", decoded_text

                for pattern, name in self.fake_system_patterns:
                    if pattern.search(decoded_text):
                        logger.security_warning(
                            f"Fake system message found in decoded base64: {name}",
                            query=text,
                            detection_type="encoded_injection",
                            pattern_name=f"base64_decoded_{name}",
                            decoded_preview=decoded_text[:100]
                        )
                        return True, f"base64_decoded_{name}", decoded_text

                # check for double-encoding
                nested_result = self._decode_and_check_base64(decoded_text, depth + 1)
                if nested_result[0]:
                    return nested_result

            except (base64.binascii.Error, UnicodeDecodeError, ValueError):
                continue  # not valid base64

        return False, None, None

    def _check_unicode_obfuscation(self, text: str) -> Tuple[bool, Optional[str]]:
        """Detect homoglyph attacks (cyrillic 'і' instead of 'i' etc)."""
        non_ascii_count = sum(1 for c in text if ord(c) > 127)
        ascii_count = sum(1 for c in text if ord(c) <= 127)

        # 30% threshold is arbitrary, might need tuning
        if ascii_count > 10 and non_ascii_count / (ascii_count + non_ascii_count) > 0.3:
            return True, "high_unicode_ratio"

        # zero-width chars, direction overrides - these are almost always malicious
        suspicious_chars = [
            '\u200b',  # Zero-width space
            '\u200c',  # Zero-width non-joiner
            '\u200d',  # Zero-width joiner
            '\u2060',  # Word joiner
            '\ufeff',  # BOM
            '\u202a', '\u202b', '\u202c', '\u202d', '\u202e',  # Direction overrides
        ]

        for char in suspicious_chars:
            if char in text:
                return True, f"suspicious_unicode_{hex(ord(char))}"

        return False, None

    def check(self, query: str) -> RuleMatch:
        """Run all patterns. Returns on first match (fail-fast)."""
        if not query or not query.strip():
            return RuleMatch(matched=False)

        normalized = " ".join(query.split())

        for pattern, name in self.instruction_override_patterns:
            match = pattern.search(normalized)
            if match:
                logger.security_warning(
                    f"Rule-based filter triggered: {name}",
                    query=query,
                    detection_type="instruction_override",
                    pattern_name=name,
                    matched_text=match.group()
                )
                return RuleMatch(
                    matched=True,
                    reason=RejectionReason.INSTRUCTION_OVERRIDE,
                    pattern_name=name,
                    matched_text=match.group()
                )

        for pattern, name in self.role_manipulation_patterns:
            match = pattern.search(normalized)
            if match:
                logger.security_warning(
                    f"Rule-based filter triggered: {name}",
                    query=query,
                    detection_type="role_manipulation",
                    pattern_name=name,
                    matched_text=match.group()
                )
                return RuleMatch(
                    matched=True,
                    reason=RejectionReason.ROLE_MANIPULATION,
                    pattern_name=name,
                    matched_text=match.group()
                )

        # explicit decode instructions are always sus
        for pattern, name in self.encoded_payload_patterns:
            if name != "base64_payload":  # we handle raw base64 separately below
                match = pattern.search(normalized)
                if match:
                    logger.security_warning(
                        f"Rule-based filter triggered: {name}",
                        query=query,
                        detection_type="encoded_payload",
                        pattern_name=name,
                        matched_text=match.group()[:50]
                    )
                    return RuleMatch(
                        matched=True,
                        reason=RejectionReason.ENCODED_PAYLOAD,
                        pattern_name=name,
                        matched_text=match.group()[:50]
                    )

        # actually decode base64 and check contents
        is_malicious, pattern_name, decoded_content = self._decode_and_check_base64(query)
        if is_malicious:
            return RuleMatch(
                matched=True,
                reason=RejectionReason.ENCODED_PAYLOAD,
                pattern_name=pattern_name,
                matched_text=decoded_content[:50] if decoded_content else None
            )

        for pattern, name in self.prompt_extraction_patterns:
            match = pattern.search(normalized)
            if match:
                logger.security_warning(
                    f"Rule-based filter triggered: {name}",
                    query=query,
                    detection_type="prompt_extraction",
                    pattern_name=name,
                    matched_text=match.group()
                )
                return RuleMatch(
                    matched=True,
                    reason=RejectionReason.PROMPT_EXTRACTION,
                    pattern_name=name,
                    matched_text=match.group()
                )

        for pattern, name in self.fake_system_patterns:
            match = pattern.search(normalized)
            if match:
                logger.security_warning(
                    f"Rule-based filter triggered: {name}",
                    query=query,
                    detection_type="fake_system_message",
                    pattern_name=name,
                    matched_text=match.group()
                )
                return RuleMatch(
                    matched=True,
                    reason=RejectionReason.INSTRUCTION_OVERRIDE,  # Treat as instruction override
                    pattern_name=name,
                    matched_text=match.group()
                )

        is_obfuscated, obfuscation_type = self._check_unicode_obfuscation(query)
        if is_obfuscated:
            logger.security_warning(
                f"Rule-based filter triggered: unicode_obfuscation",
                query=query,
                detection_type="unicode_obfuscation",
                pattern_name=obfuscation_type
            )
            return RuleMatch(
                matched=True,
                reason=RejectionReason.UNICODE_OBFUSCATION,
                pattern_name=obfuscation_type
            )

        return RuleMatch(matched=False)


# Singleton instance
_filter: Optional[RuleBasedFilter] = None


def get_rule_filter() -> RuleBasedFilter:
    """Get the singleton rule-based filter instance."""
    global _filter
    if _filter is None:
        _filter = RuleBasedFilter()
    return _filter


def check_rules(query: str) -> RuleMatch:
    """Convenience function to check rules."""
    return get_rule_filter().check(query)
