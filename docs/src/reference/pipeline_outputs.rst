Pipeline output files
=====================

This page lists the files that a run of the instrumental calibration pipeline
creates, and the settings that control them. To check the outputs of a run step by
step, see :doc:`../how_to/verify_pipeline_outputs`.

Each run creates its own folder, named with the start time:

.. code-block:: text

   output/ska_sdp_instrumental_calibration_<date>T<time>/

New here? Start with the `Main result`_. The other files help you check how the
pipeline got there, or find out what went wrong.

.. note::

   - In the names below, ``<MS>`` is the input name without ``.ms`` (``test`` for
     ``test.ms``).
   - **[delay]** marks files that only appear when ``delay_calibration`` is on.
     It is on in the default config file, which the
     :ref:`test.ms example <test-ms-example>` uses.

No ``plots/`` or ``gaintables/`` folder in your run? See
`Turn output files on or off`_.

Folder structure
----------------

A run with the default config file looks like this. ``<run>`` is short for
``ska_sdp_instrumental_calibration_<date>T<time>``. Files marked ``*`` are only
created when turned on in the config file; they are on by default. See
`Turn output files on or off`_.

.. code-block:: text

   output/
   `-- <run>/
       |-- <FIELD>_gaintable.h5parm                             MAIN RESULT
       |-- gaintables/
       |   `-- <MS>/
       |       |-- delay.clock.h5parm                           * [delay]
       |       |-- delay.gaintable.h5parm                       * [delay]
       |       |-- bandpass_initialisation.gaintable.h5parm     *
       |       `-- bandpass.gaintable.h5parm                    *
       |-- plots/
       |   `-- <MS>/
       |       |-- bandpass-all_station_amp_vs_freq.png         *
       |       |-- bandpass-gain-amp-freq.png                   *
       |       |-- bandpass-gain-phase-freq.png                 *
       |       |-- bandpass-leakage-amp-freq.png                *
       |       |-- bandpass-leakage-phase-freq.png              *
       |       |-- delay_station_delay.png                      * [delay]
       |       |-- delay-gain-amp-freq.png                      * [delay]
       |       |-- delay-gain-phase-freq.png                    * [delay]
       |       |-- delay-leakage-amp-freq.png                   * [delay]
       |       `-- delay-leakage-phase-freq.png                 * [delay]
       |-- sky/
       |   `-- <MS>/
       |       `-- sky_model.csv                                * sources used
       |-- <run>.log                                            messages from the run
       |-- <run>.config.yaml                                    settings used
       |-- <run>.cli.yaml                                       command-line options
       `-- .cache/                                              hidden working copy

Each part is explained below.

Main result
-----------

Location: ``output/<run>/<FIELD>_gaintable.h5parm``

This is the file you normally need. Each station slightly distorts the signal it
receives. The pipeline measures that distortion and saves it here, so that it
can be removed from the data later.

For every station, frequency channel and polarisation it stores:

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :width: 100%
   :class: output-files

   * - Value
     - Meaning
   * - amplitude
     - How much the station scales the signal strength
   * - phase
     - How much the station shifts the signal's wave (radians)
   * - weight
     - How far to trust the value (0 = flagged, do not use)

Polarisation has four values. XX and YY are the main signals of the two antenna
directions (X and Y); XY and YX are the leakage between them.

``<FIELD>`` is the name of the observed sky field, read from the input data. For
``test.ms``, the file is ``CAL_FIELD_gaintable.h5parm``. If the field has no name,
the file is ``UNKNOWN_FIELD_gaintable.h5parm``.

To look inside the file, see :doc:`../how_to/open_h5parm_files`.

gaintables/: solutions from each stage
--------------------------------------

Location: ``output/<run>/gaintables/<MS>/``

The pipeline works out the distortion in stages. These files save the result of
each stage. You only need them to check one stage on its own: the main result
already combines the delay and bandpass corrections.

A "gain" is the amplitude and phase described above, taken together.

Stage 1: delay [delay]
~~~~~~~~~~~~~~~~~~~~~~

The signal reaches some stations slightly early or late. This makes the phase
change steadily with frequency.

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :width: 100%
   :class: output-files

   * - File
     - Contents
   * - ``delay.clock.h5parm``
     - The delay of each station, in seconds, for XX and YY (plus a constant
       offset)
   * - ``delay.gaintable.h5parm``
     - The same delays written as gains. Only the phase changes; the XX and YY
       amplitudes stay at 1.

Stage 2: bandpass
~~~~~~~~~~~~~~~~~

A station does not respond equally at every frequency. The bandpass is that
response, channel by channel.

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :width: 100%
   :class: output-files

   * - File
     - Contents
   * - ``bandpass_initialisation.gaintable.h5parm``
     - A first estimate, used as the starting point
   * - ``bandpass.gaintable.h5parm``
     - The final bandpass, refined from that estimate

plots/: pictures of the solutions
---------------------------------

Location: ``output/<run>/plots/<MS>/``

Pictures of the solutions, and the quickest way to check a run. Open them with
any image viewer. Start with the first one. "gain" in a plot name means the main
signals, XX and YY.

Bandpass plots
~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :width: 100%
   :class: output-files

   * - File
     - Contents
   * - ``bandpass-all_station_amp_vs_freq.png``
     - Amplitude of all stations together; look for a station unlike the others
   * - ``bandpass-gain-amp-freq.png``
     - Amplitude, one panel per station
   * - ``bandpass-gain-phase-freq.png``
     - Phase, one panel per station
   * - ``bandpass-leakage-amp-freq.png``
     - Leakage amplitude (XY and YX)
   * - ``bandpass-leakage-phase-freq.png``
     - Leakage phase (XY and YX)

Delay plots [delay]
~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :width: 100%
   :class: output-files

   * - File
     - Contents
   * - ``delay_station_delay.png``
     - Delay of each station in nanoseconds, on a map and as a line plot
   * - ``delay-gain-*.png``, ``delay-leakage-*.png``
     - Same as the bandpass plots, but for the delay stage

sky/: sky model
---------------

Location: ``output/<run>/sky/<MS>/sky_model.csv``

The list of radio sources (position and brightness) that the pipeline compared
your data with. It can be shorter than the list you supplied: sources too far
from the centre of the field (``fov``) or too faint (``flux_limit``) are left
out.

Files generated during the run: log, settings and cache
-------------------------------------------------------

Location: ``output/<run>/``

The pipeline also writes these files while it runs. They record what it did, and
with which settings:

.. list-table::
   :header-rows: 1
   :widths: 40 60
   :width: 100%
   :class: output-files

   * - File
     - Contents
   * - ``*.log``
     - Messages from the run; look here first if a run fails
   * - ``*.config.yaml``
     - The settings used for this run
   * - ``*.cli.yaml``
     - The command-line options you typed
   * - ``.cache/``
     - A working copy of the input data (about 9 MB for ``test.ms``). The
       folder is hidden: use ``ls -a`` to see it.

.. _turn-output-files-on-or-off:

Turn output files on or off
---------------------------

Settings in the config file control which files a run creates: ``true`` creates
the files, ``false`` stops them. If a folder is missing from your run, check that
its settings are ``true``. The main result, log and settings files do not depend
on the settings in this table.

All of these are ``true`` in the default config file. They are under
``parameters``:

.. list-table::
   :header-rows: 1
   :widths: 45 55
   :width: 100%
   :class: output-files

   * - Setting
     - Files it controls
   * - ``delay_calibration.export_gaintable``
     - ``delay.clock.h5parm`` and ``delay.gaintable.h5parm``
   * - ``bandpass_initialisation.export_gaintable``
     - ``bandpass_initialisation.gaintable.h5parm``
   * - ``bandpass_calibration.export_gaintable``
     - ``bandpass.gaintable.h5parm``
   * - ``delay_calibration.plot_config.plot_table``
     - All delay plots
   * - ``bandpass_calibration.plot_config.plot_table``
     - All bandpass plots
   * - ``predict_vis.export_sky_model``
     - ``sky_model.csv``

In the config file
~~~~~~~~~~~~~~~~~~

Find the setting under its stage and change the value. For example, to stop the
bandpass plots but keep the bandpass gaintable:

.. code-block:: yaml

   parameters:
     bandpass_calibration:
       plot_config:
         plot_table: false
       export_gaintable: true

On the command line
~~~~~~~~~~~~~~~~~~~

To change a setting for one run without editing the config file, add ``--set``
with the full name of the setting to the ``run`` command:

.. code-block:: bash

   --set parameters.bandpass_calibration.plot_config.plot_table false

Turn off the delay stage
~~~~~~~~~~~~~~~~~~~~~~~~

The settings above only control the files; the stage still runs. To skip the
delay stage itself, set ``delay_calibration`` to ``false`` under ``pipeline``.
None of the **[delay]** files are then created, and the main result has no delay
correction:

.. code-block:: yaml

   pipeline:
     delay_calibration: false

For all the settings of each stage, see
:doc:`stage_parameters`.
