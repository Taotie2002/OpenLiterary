"""Round 173: preserve EPUB citation blocks and explain audit failures.

Moby Dick's Extracts chapter stores each quotation's attribution in
``blockquote > cite`` without a nested ``<p>``.  The block extractor used to
drop those citations silently, leaving chapter coverage at 84.760% while the
overall coverage stayed above 99.5%.
"""
from __future__ import annotations

from pathlib import Path

import pytest


MOBY_DICK_EPUB = Path('/home/zyu/books/moby_dick.epub')


def test_blockquote_cite_is_preserved():
    from src.splitters import _epub_clean_html_text

    html = ('<html><body><blockquote><p>“A whale quote.”</p>'
            '<cite>Ten Voyages to Spitzbergen, p. 12.</cite></blockquote>'
            '</body></html>')
    out = _epub_clean_html_text(html)
    assert '“A whale quote.”' in out
    assert 'Ten Voyages to Spitzbergen, p. 12.' in out


def test_blockquote_bare_text_and_cite_are_both_preserved():
    from src.splitters import _epub_clean_html_text

    html = ('<html><body><p>章首</p><blockquote>Quoted here '
            '<cite>Author</cite></blockquote></body></html>')
    out = _epub_clean_html_text(html)
    assert 'Quoted here' in out
    assert 'Author' in out
    assert out.count('Author') == 1


def test_list_item_bare_text_and_cite_are_both_preserved():
    from src.splitters import _epub_clean_html_text

    html = ('<html><body><p>intro</p><li>see '
            '<cite>Book</cite></li></body></html>')
    out = _epub_clean_html_text(html)
    assert 'see' in out
    assert 'Book' in out
    assert out.count('Book') == 1


def test_inline_cite_is_not_extracted_twice():
    from src.splitters import _epub_clean_html_text

    html = '<html><body><p>Body text <cite>Source One</cite> ends.</p></body></html>'
    out = _epub_clean_html_text(html)
    assert out == 'Body text Source One ends.'
    assert out.count('Source One') == 1


def test_table_rows_keep_block_boundaries_for_toc_stripping():
    from src.splitters import _epub_clean_html_text, _strip_epub_front_matter

    html = (
        '<html><body><p>Title</p><h2>Contents</h2>'
        '<table>'
        '<tr><td>CHAPTER I.</td><td>Down the Rabbit-Hole</td></tr>'
        '<tr><td>CHAPTER II.</td><td>The Pool of Tears</td></tr>'
        '</table><p>Body text.</p></body></html>'
    )
    cleaned = _epub_clean_html_text(html)
    stripped = _strip_epub_front_matter(cleaned)
    assert 'CHAPTER I. Down the Rabbit-Hole' in cleaned
    assert 'CHAPTER II. The Pool of Tears' in cleaned
    assert 'Down the Rabbit-Hole' not in stripped
    assert 'Body text.' in stripped


def test_audit_exposes_chapter_floor_failure(tmp_path):
    from src.splitters import run_conversion_audit

    full_words = ' '.join(f'word{i:04d}' for i in range(10000))
    short_words = ' '.join(f'part{i:02d}' for i in range(100))
    short_md = ' '.join(f'part{i:02d}' for i in range(85))
    sources = {
        'ch01': [f'<html><body><p>{full_words}</p></body></html>'],
        'ch02': [f'<html><body><p>{short_words}</p></body></html>'],
    }
    result = run_conversion_audit(
        sources, [('ch01', full_words), ('ch02', short_md)], [],
        tmp_path / '_conversion_audit.md')

    assert result['overall'] >= 0.995
    assert result['ok'] is False
    assert result['min_coverage'] == pytest.approx(0.85)
    assert result['below_floor'] == [
        {'chapter': 'ch02', 'coverage': pytest.approx(0.85)}
    ]
    report = (tmp_path / '_conversion_audit.md').read_text(encoding='utf-8')
    assert '最低单章覆盖率: 85.000%' in report
    assert '低于单章下限: ch02 85.000%' in report


def test_input_prep_excluded_front_matter_is_not_a_coverage_floor_failure(tmp_path):
    from src.splitters import EpubSplitter

    contents_text = (
        'Contents The 13th of October 1 King Victor 8 Further Explanations 15 '
        'Anthony Signs on for a New Job 22 Sundry Details 31'
    )
    body_text = 'Chapter body survives conversion without token loss.'
    splitter = object.__new__(EpubSplitter)
    splitter.output_dir = tmp_path
    splitter._chapter_sources = {
        'ch01': [f'<html><body><p>{contents_text}</p></body></html>'],
        'ch02': [f'<html><body><p>{body_text}</p></body></html>'],
    }
    splitter.chapters = [
        ('ch01', '# Contents\n\nContents The 13th of October'),
        ('ch02', f'# Chapter 1\n\n{body_text}'),
    ]
    splitter._skipped_docs = []
    splitter._excluded_ids = {'ch01'}
    splitter.chapter_structure = {'parts': [], 'chapters': []}

    splitter._validate_split()

    assert splitter.audit_result['ok'] is True
    assert 'ch01' not in splitter.audit_result['chapter_results']
    report = (tmp_path / '_conversion_audit.md').read_text(encoding='utf-8')
    assert '按 input_prep 排除的非正文章节（不计入审计）' in report
    assert 'ch01（oracle tokens=' in report


@pytest.mark.skipif(not MOBY_DICK_EPUB.exists(), reason='Moby Dick EPUB 缺失')
def test_moby_dick_extracts_citations_and_audit(tmp_path):
    from src.splitters import EpubSplitter

    splitter = EpubSplitter(str(MOBY_DICK_EPUB), str(tmp_path))
    chapters = dict(splitter.split())

    extracts = chapters['ch04']
    assert 'Ten Voyages to Spitzbergen' in extracts
    assert 'History of Nantucket' in extracts
    assert splitter.audit_result['ok'] is True
    assert splitter.audit_result['chapter_results']['ch04']['coverage'] == 1.0
