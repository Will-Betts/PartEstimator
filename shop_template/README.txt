SHOP FOLDER TEMPLATE
====================

This is a reference copy of the shop folder, kept in the repository so you
can see what goes in it. The program NEVER reads this folder. Your real
shop folder is

    PartEstimator\shop\        (beside run.bat)

which the program creates the first time it starts, and which git ignores,
so an update never overwrites your data and it is never pushed anywhere.

To start a new install from this template, copy it to PartEstimator\shop\ --
only if there is no shop folder yet, never over your real one.


WHAT GOES IN THE SHOP FOLDER
----------------------------

    settings.json          Settings... -- written when you first press Save
                           (not in the template: defaults apply until then)
    custom_extrusions.csv  your own extrusion profiles -- written by the
                           Stock panel (not in the template)
    punches.csv            press brake punches   (Sheet Metal > Bends >
    dies.csv               press brake dies        Tooling..., or Excel)
    tuning\                the shop tuning library


PUNCHES AND DIES
----------------

punches.csv and dies.csv here are header-only, as the program writes them.
punches_example.csv and dies_example.csv show filled-in rows: copy rows from
them into the real files and change them to your own tools. Do not leave
the example rows unchanged -- every row in punches.csv or dies.csv is a real
tool to the program. (The example files themselves are never read.)

  punches.csv
    name             any unique name
    tip_radius       punch tip radius, in the row's units
    angle            degrees; blank = 88
    max_tons_per_ft  rating: tons/ft on an inch row, tonnes/m on a mm row;
                     blank = not checked
    units            in or mm (the row's lengths and rating)
    notes            anything
    height           tip to holder; blank = 4 in            } the tool's shape,
    style            straight or gooseneck; blank = straight } for the bend
    relief           gooseneck neck set-back; blank = 2 in   } sequence check

  dies.csv
    name, v_opening, angle, max_tons_per_ft, units, notes    as above
    width            die block width; blank = V + 1 in (at least 1.6 x V)
    height           die height; blank = 2.5 in

Moving to a new PC or a new copy of the tool: copy your real shop folder
across. Nothing else the tool writes is yours.
