"""
Text processing utilities for preference datasets.

Provides helpers for HTML stripping (used by StackExchange loader)
and prompt extraction (used by Anthropic HH loader).
"""

from bs4 import BeautifulSoup, NavigableString


def extract_anthropic_prompt(prompt_and_response: str) -> str:
    """Extract the prompt portion from an Anthropic HH-RLHF conversation.

    The Anthropic dataset stores full conversations as a single string.
    This function finds the last "\\n\\nAssistant:" marker to split the
    prompt from the response.

    Args:
        prompt_and_response: Full conversation string containing both
            the prompt and the response.

    Returns:
        The prompt portion of the conversation, ending with "\\n\\nAssistant:".

    Raises:
        AssertionError: If the conversation does not contain "\\n\\nAssistant:".
    """
    search_term = "\n\nAssistant:"
    search_term_idx = prompt_and_response.rfind(search_term)
    assert search_term_idx != -1, (
        f"Prompt and response does not contain '{search_term}'"
    )
    return prompt_and_response[: search_term_idx + len(search_term)]


def strip_html_tags(html_string: str) -> str:
    """Strip HTML tags from a string, preserving <code> tag contents.

    Used for cleaning StackExchange answers which contain HTML markup.
    Paragraph text is extracted directly, while code blocks are preserved
    with <code> markers.

    Args:
        html_string: Raw HTML string to clean.

    Returns:
        Cleaned text with HTML tags removed but code blocks preserved.
    """
    soup = BeautifulSoup(html_string, "html.parser")

    text = []
    for element in soup.children:
        if isinstance(element, NavigableString):
            continue
        if element.name == "p":
            text.append(
                "".join(
                    child.string
                    for child in element.children
                    if isinstance(child, NavigableString)
                )
            )
        elif element.name == "pre":
            for code in element.find_all("code"):
                text.append("<code>" + code.get_text() + "</code>")
        elif element.name == "code":
            text.append("<code>" + element.get_text() + "</code>")

    return "\n\n".join(text)
