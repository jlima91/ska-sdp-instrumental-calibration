How to inspect pipeline outputs
===============================

This guide shows how to check the outputs of an instrumental calibration run: that
the run finished, that the solutions look reasonable, and where the main result is.
Do this after every run, before you apply the solutions to other data.

Related
-------

- :doc:`../reference/pipeline_outputs`: every output file, and the settings that
  turn them on or off
- :doc:`open_h5parm_files`
- :doc:`interpret_qa_diagnostics`
- :doc:`../stage_config`
- :doc:`Quickstart <../cli_usage>`

Prerequisites
-------------

- The pipeline is installed. See the :doc:`Installation Guide <../installation>`.
- You have the output folder of a pipeline run. To create one, follow the
  :doc:`Quickstart <../cli_usage>` with your own measurement set, or the
  :ref:`test.ms example <test-ms-example>` without any data of your own.
- You have a web browser for the QA report, and Python with ``h5py`` or VS Code for
  the ``.h5parm`` files.

Steps
-----

The commands below assume that the run used ``--output output``. Run them in the
folder that contains ``output/``, all in the same terminal.

#. Find the run folder. Each run creates its own, named with the start time. This
   selects the latest one and lists what is in it:

   .. code-block:: bash

      RUN=$(ls -td output/ska_sdp_instrumental_calibration_*/ | head -n 1)
      ls "$RUN"

#. Check that the run finished. The end of the log should show ``FINISH``:

   .. code-block:: bash

      tail "$RUN"/*.log

#. Create the QA report, the quickest way to check the solutions:

   .. code-block:: bash

      ska-sdp-instrumental-calibration qa-metric --output "$RUN"
      ls "$RUN"/qa-reports/*/index.html

   Open ``index.html`` in a web browser. It has links to the bandpass and delay plots.
   For the options of ``qa-metric``, see the :doc:`Quickstart <../cli_usage>`.

   .. note::

      Versions up to 2.1.0 have no ``qa-metric`` subcommand, but create the plots during
      the run. Look at the images in ``"$RUN"/plots/`` instead. For what each plot shows,
      see :doc:`../reference/pipeline_outputs`.

#. Open the main result, ``<FIELD>_gaintable.h5parm``, where ``<FIELD>`` is the name
   of the observed sky field. It has the amplitude, phase and weight for every
   station, frequency channel and polarisation:

   .. code-block:: bash

      ls "$RUN"/*_gaintable.h5parm

   To look inside it, see :doc:`open_h5parm_files`.

#. If something looks wrong, check the stages one at a time. The ``gaintables/``
   folder has the solutions from each stage:

   .. code-block:: bash

      ls "$RUN"/gaintables/*/

Verification
------------

The outputs are ready to use if:

- the log shows ``FINISH``
- the run folder contains ``<FIELD>_gaintable.h5parm``
- all stations follow a similar curve in the plots, or you know why one doesn't

If you ran the :ref:`test.ms example <test-ms-example>`, compare your results with
these to see if the run looks normal.

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :width: 100%
   :class: output-files

   * - Item
     - Expected for ``test.ms``
   * - Data
     - 18 stations, 100 channels (50-124 MHz)
   * - Amplitude
     - XX and YY are close to 1, with more scatter at low frequency
   * - Delay
     - Within about 3 nanoseconds for every station

FAQ
---

**Which file do I need?**
   Normally only the main result, ``<FIELD>_gaintable.h5parm``. It already combines
   the delay and bandpass corrections. The other files help you check how the
   pipeline got there.

**Why is the main result called** ``UNKNOWN_FIELD_gaintable.h5parm`` **?**
   The field has no name in the input data.

**How do I turn output files on or off?**
   Use ``--no-export-intermediate-data`` for the intermediate files, and the settings in
   the config file for the plots and the sky model. See :ref:`turn-output-files-on-or-off`.

**Which settings did a run use?**
   See ``*.config.yaml`` in the run folder for the settings, and ``*.cli.yaml`` for
   the command-line options.

Troubleshooting
---------------

**The run failed, or the log does not show** ``FINISH``
   Read the last messages in the ``*.log`` file in the run folder.

**The** ``plots/`` **folder is missing**
   This is expected: the stage plots are off by default. Use the QA report, or turn the
   plots on. See :ref:`turn-output-files-on-or-off`.

**The** ``gaintables/`` **folder is missing, or** ``qa-metric`` **says "No run metadata found"**
   The run probably used ``--no-export-intermediate-data``. Run the pipeline again without
   it. For ``qa-metric``, also check that ``--output`` is the run folder, not the
   ``output/`` folder that contains it.

**A section of the QA report shows an error**
   The files that it needs are missing, usually because the stage that writes them is off.
   For example, ``flag_gain`` is off by default. The other sections are not affected.

**There are no delay files**
   They are only created when the ``delay_calibration`` stage is on. Check that it
   is ``true`` under ``pipeline`` in the config file.

**The sky model has fewer sources than the one supplied**
   This is expected. Sources too far from the centre of the field (``fov``) or too
   faint (``flux_limit``) are left out.

**An** ``.h5parm`` **file does not open**
   It is a binary file, so a text editor cannot show it. See
   :doc:`open_h5parm_files`.
