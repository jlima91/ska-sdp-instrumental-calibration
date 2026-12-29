How to open H5parm files
========================

The pipeline saves its calibration solutions in ``.h5parm`` files. This guide
shows how to look inside one, either with Python or in VS Code. Use it to check
the solutions after a run, or to find the name and shape of a dataset before
using it in your own code.

An ``.h5parm`` file is a binary HDF5 file, so a text editor cannot show it. It
is organised like folders:

.. code-block:: text

   solution set (sol000) / solution table (e.g. phase000) / datasets (val, ...)

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Item
     - Meaning
   * - Table name
     - Type of solution: amplitude, phase, clock (delay), ...
   * - ``val``
     - The solutions
   * - ``weight``
     - Weight of each solution, same shape as ``val`` (0 = flagged)
   * - ``AXES``
     - Order of the axes in ``val``, e.g. ``time,ant,freq,pol``
   * - ``time``, ``ant``, ``freq``, ``pol``
     - Labels for each axis; a file only has the ones it needs

Related
-------

- :doc:`verify_pipeline_outputs`
- :doc:`../reference/pipeline_outputs`: which H5parm files a run creates, and what
  each one contains
- :doc:`interpret_qa_diagnostics`
- :doc:`setup_dev_environment`

Prerequisites
-------------

- An ``.h5parm`` file from a pipeline run. To create one, follow the
  :ref:`test.ms example <test-ms-example>` in the Quickstart.
- For Method 1: a Python environment with ``h5py``. The environment the pipeline
  is installed in already has it.
- For Method 2: VS Code. No Python is needed.

Steps
-----

Choose one of the two methods. Python suits scripts and exact values; H5Web suits
browsing and quick plots.

.. _h5parm-python:

Method 1: Python (h5py)
~~~~~~~~~~~~~~~~~~~~~~~

Activate the Python environment that has ``h5py``, then:

#. Choose the file:

   .. code-block:: bash

      export H5=/path/to/your_file.h5parm

#. See everything in it: name, shape, type, attributes, range and first values:

   .. code-block:: bash

      python - << 'EOF'
      import os
      import h5py
      import numpy as np

      def show(name, obj):
          if isinstance(obj, h5py.Group):
              print(f"\n[{name}]", dict(obj.attrs))
              return
          print(f"  {name}  shape={obj.shape}  type={obj.dtype}", dict(obj.attrs))
          data = np.asarray(obj[()])
          if data.size and np.issubdtype(data.dtype, np.number):
              print("      min/max:", np.nanmin(data), np.nanmax(data))
          print("      first values:", data.ravel()[:5])

      with h5py.File(os.environ["H5"], "r") as f:   # "r" = read-only
          f.visititems(show)
      EOF

#. Look closer at one item. Start ``python``, then type these line by line,
   using the names printed in the previous step:

   .. code-block:: python

      import os, h5py
      f = h5py.File(os.environ["H5"], "r")
      list(f)                              # solution sets
      list(f["sol000"])                    # solution tables
      t = f["sol000/<table>"]              # replace <table> with a name from above
      list(t)                              # datasets in the table
      t["val"].attrs["AXES"]               # order of the axes in val
      t["val"].shape                       # length of each axis
      t["ant"][:]                          # labels of one axis
      t["val"][0]                          # values at the first index of the first axis
      f.close()

.. _h5parm-h5web:

Method 2: H5Web in VS Code
~~~~~~~~~~~~~~~~~~~~~~~~~~

H5Web is a VS Code extension that shows HDF5 files as a tree with tables and
plots. No Python is needed.

#. Install the extension (once; skip if already installed):

   .. code-block:: bash

      code --install-extension h5web.vscode-h5web

#. Make ``.h5parm`` files open in H5Web (once). Press :kbd:`Ctrl+Shift+P`,
   choose **Preferences: Open User Settings (JSON)**, then add:

   .. code-block:: text

      "workbench.editorAssociations": {
          "*.h5parm": "h5web.viewer"
      }

#. Click the ``.h5parm`` file in the VS Code Explorer to open it.

#. Explore it:

   - In the tree on the left, expand ``sol000``, then a table (e.g.
     ``amplitude000``).
   - Click ``val`` to display the solutions.
   - Choose the view at the top: **Matrix** (numbers), **Line** (curve) or
     **Heatmap** (image).
   - Use the dimension controls to choose which axis is x (and y for a heatmap),
     and the sliders to pick an index on the other axes. The axes are numbered
     from 0, in the order given by ``AXES``.
   - Click **Inspect** to see the shape, type and attributes, including
     ``AXES``; click **Display** to go back to the values.

Example: amplitude against frequency for one station
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In ``<FIELD>_gaintable.h5parm``, open ``sol000/amplitude000/val`` and choose
**Line**. ``AXES`` is ``time,ant,freq,pol``, so set:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Control
     - Setting
   * - x axis
     - ``freq`` (third axis)
   * - ``time`` slider
     - 0
   * - ``ant`` slider
     - Station index; click the ``ant`` dataset to see the names
   * - ``pol`` slider
     - 0 = XX, 1 = XY, 2 = YX, 3 = YY

Verification
------------

The file is open and readable if you can see:

- the solution set ``sol000``, with at least one solution table in it
- a ``val`` and a ``weight`` dataset of the same shape in that table
- the order of the axes, in the ``AXES`` attribute of ``val``

FAQ
---

**Which file should I open first?**
   The main result, ``<FIELD>_gaintable.h5parm``, at the top of the run folder.

**How do I know which axis is which?**
   Read the ``AXES`` attribute of ``val``. It lists the axes in order, e.g.
   ``time,ant,freq,pol``.

**What does a weight of 0 mean?**
   The solution is flagged: do not use it.

Troubleshooting
---------------

**The file opens as text, or VS Code shows a "binary file" message**
   Right-click the file and choose **Open With...**, then **H5Web (any
   extension)**. To make this the default, see step 2 of :ref:`h5parm-h5web`.

**ModuleNotFoundError: No module named 'h5py'**
   The Python environment is not active. Activate it and try again.

**KeyError when reading a table**
   The table names differ between files. List them with ``list(f["sol000"])``
   and use one of those names.
