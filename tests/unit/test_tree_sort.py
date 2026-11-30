# Copyright (C) 2025-2026 Miguel Rocha Patricio
# SPDX-License-Identifier: AGPL-3.0-or-later (see LICENSE)
"""Sorting a table on a clicked heading, read back from the text shown."""
from gui.utils.tree_sort import cell_key, next_order, sort_tree


class _Tree:
    """The part of a ttk.Treeview sort_tree uses."""

    def __init__(self, rows):
        self.rows = dict(rows)               # iid -> {'text':…, col: value}
        self.order = list(self.rows)

    def get_children(self, _parent=''):
        return tuple(self.order)

    def item(self, k, option):
        return self.rows[k][option]

    def set(self, k, col):
        return self.rows[k][col]

    def move(self, k, _parent, i):
        self.order.remove(k)
        self.order.insert(i, k)


def test_numbers_fractions_and_dots_rank_as_values():
    assert cell_key('+0.64') < cell_key('1.14') < cell_key('129%')
    assert cell_key('2/2') > cell_key('4/5')               # 100% over 80%
    assert cell_key('5/5') > cell_key('2/2')               # same share: more found
    assert cell_key('●●●') > cell_key('●●') > cell_key('●')
    assert cell_key('-0.75', absolute=True) > cell_key('0.5', absolute=True)
    assert cell_key('Poor') == (1, 'poor')
    assert cell_key('—') is None and cell_key('') is None


def test_blanks_stay_last_both_ways_and_pinned_rows_keep_the_top():
    t = _Tree({'ref': {'snr': '50'}, 'a': {'snr': '198'}, 'b': {'snr': '—'},
               'c': {'snr': '103'}, 'd': {'snr': '7'}})
    sort_tree(t, 'snr', True, pinned=['ref'])
    assert t.order == ['ref', 'a', 'c', 'd', 'b']
    sort_tree(t, 'snr', False, pinned=['ref'])
    assert t.order == ['ref', 'd', 'c', 'a', 'b']


def test_the_tree_column_sorts_on_the_item_text():
    t = _Tree({'1': {'text': 'beta'}, '2': {'text': 'Alpha'}, '3': {'text': 'gamma'}})
    sort_tree(t, '#0', False)
    assert t.order == ['2', '1', '3']


def test_a_click_starts_largest_first_and_a_second_reverses():
    assert next_order(None, 'snr') == ('snr', True)
    assert next_order(('snr', True), 'snr') == ('snr', False)
    assert next_order(('snr', False), 'r') == ('r', True)
    assert next_order(None, 'name', text=True) == ('name', False)
