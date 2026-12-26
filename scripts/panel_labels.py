"""Where each label stands in textures/panel_labels.png. make_look.py draws them, panels.py uses them.

The picture is 2048 x 2048 pixels, in cells of 128 pixels. label: (column, row from the top, cells wide, cells high).
"""
CELLS = 16
NAMES = ('PUMP P-101', 'PUMP P-102', 'PUMP P-103', 'GENERATOR', 'LIGHTING', 'AIR DUCT', 'VALVES EAST', 'VALVES WEST',
         'SPARE 1', 'SPARE 2', 'MAIN SUPPLY', 'CONTROL PANEL')
LABELS = {**{name: (4 * (i % 4), i // 4, 4, 1) for i, name in enumerate(NAMES)},
          'on': (0, 3, 1, 2), 'off': (1, 3, 1, 2), 'mode': (2, 3, 2, 2), 'counter': (4, 3, 2, 1), 'on_off': (4, 5, 6, 1),
          'data': (6, 3, 2, 2), 'warning': (8, 3, 2, 2), 'touch': (10, 3, 3, 2), 'fan': (0, 5, 4, 5),
          'on_off_strip': (4, 6, 1, 4), 'orange_tag': (5, 6, 3, 1), 'checked': (8, 6, 2, 2)}
