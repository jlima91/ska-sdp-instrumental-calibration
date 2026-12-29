How to configure the stages
===========================

This guide shows how to choose which stages of an INST pipeline run, and how to change
their parameters. Do this before a run, to give the pipeline your sky model and to adapt
the calibration to your data.

The settings are in a YAML config file, which has these sections:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Section
     - Contents
   * - ``pipeline``
     - The stages, each turned on (``true``) or off (``false``)
   * - ``parameters``
     - The parameters of each stage
   * - ``global_parameters``
     - Settings which do not belong to one stage. Only used to reorder the stages, see
       :doc:`experimental_pipeline`

Related
-------

- :doc:`reference/stage_parameters`: every stage and parameter, with the default values
- :doc:`pipeline_flow`: what each stage does, and the order in which they run
- :doc:`running_pipeline`
- :doc:`experimental_pipeline`
- :ref:`turn-output-files-on-or-off`

Prerequisites
-------------

- The pipeline is installed. See the :doc:`Installation Guide <installation>`.
- You have a sky model file for your data, in GLEAM or SKA LSM (``.csv``) format.

Steps
-----

The examples use ``ska-sdp-instrumental-calibration``. The target pipelines work the same
way, with their own command and config file:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Command
     - Config file
   * - ``ska-sdp-instrumental-calibration``
     - ``ska_sdp_instrumental_calibration.yaml``
   * - ``ska-sdp-instrumental-target-calibration``
     - ``ska_sdp_instrumental_target_calibration.yaml``
   * - ``ska-sdp-instrumental-target-ionospheric``
     - ``ska_sdp_instrumental_target_ionospheric_calibration.yaml``

#. Generate the default config file:

   .. code-block:: bash

      mkdir -p config
      ska-sdp-instrumental-calibration install-config --config-install-path config

#. Open ``config/ska_sdp_instrumental_calibration.yaml`` in a text editor.

#. Set the path of your sky model, under ``predict_vis``. Use ``lsm_csv_path`` for an SKA
   LSM file, or ``gleamfile`` for a GLEAM file:

   .. code-block:: yaml

      parameters:
        predict_vis:
          lsm_csv_path: /path/to/sky_model.csv

#. Turn stages on or off, under ``pipeline``. For example, to also flag the gains:

   .. code-block:: yaml

      pipeline:
        flag_gain: true

#. Change the parameters of a stage, under ``parameters``. For example, to use another
   solver for the bandpass calibration:

   .. code-block:: yaml

      parameters:
        bandpass_calibration:
          run_solver_config:
            solver: normal_equations

   For the parameters of each stage, and their allowed values, see
   :doc:`reference/stage_parameters`.

#. Run the pipeline with the config file:

   .. code-block:: bash

      ska-sdp-instrumental-calibration run \
          --config config/ska_sdp_instrumental_calibration.yaml \
          --output output \
          /path/to/data.ms

Change settings from the command line
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To try a setting without editing the config file, use these options of ``run``. They take
priority over the config file.

``--set <path> <value>`` changes one setting. The path is made of the names in the config
file, joined with dots. Repeat the option to change more settings:

.. code-block:: bash

   ska-sdp-instrumental-calibration run \
       --config config/ska_sdp_instrumental_calibration.yaml \
       --set parameters.predict_vis.fov 10 \
       --set pipeline.flag_gain true \
       --output output \
       /path/to/data.ms

``--stages <names>`` runs only the given stages, and turns off all the others:

.. code-block:: bash

   ska-sdp-instrumental-calibration run \
       --config config/ska_sdp_instrumental_calibration.yaml \
       --stages load_data predict_vis bandpass_calibration export_gain_table \
       --output output \
       /path/to/data.ms

``install-config`` also accepts ``--set``, to write the changed settings to the config
file.

Verification
------------

Each run saves the settings it used in its run folder. Check that they are the ones you
expect:

.. code-block:: bash

   RUN=$(ls -td output/ska_sdp_instrumental_calibration_*/ | head -n 1)
   cat "$RUN"/*.config.yaml

The log lists the stages that were turned on:

.. code-block:: bash

   grep "Selected stages to run" "$RUN"/*.log

FAQ
---

**Do I need every parameter in the config file?**
   No. A stage or parameter which is not in the file gets its default value.

**Which stages are off by default?**
   ``flag_gain``, ``generate_channel_rm``, ``smooth_gain_solution`` and
   ``export_visibilities``. The stages of the target pipelines are all on.

**Does the order of the stages in the config file matter?**
   No, ``run`` always uses the same order. To change it, see
   :doc:`experimental_pipeline`.

**What if I set both** ``gleamfile`` **and** ``lsm_csv_path`` **?**
   ``gleamfile`` is used, and the log shows a warning.

**Where does the sky model come from with** ``--sdm-path`` **?**
   From the SDM directory. ``gleamfile`` and ``lsm_csv_path`` are ignored. See
   :doc:`sdm_mode`.

**Are there example config files?**
   Yes, in the `configs <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/tree/main/configs>`_
   directory of the repository. Use them only as a reference, and start from the file
   written by ``install-config``, so that it matches your version of the pipeline.

Troubleshooting
---------------

**"Extra inputs are not permitted"**
   The parameter named in the message does not exist in that stage. Check its spelling and
   indentation. The config file may also come from another version of the pipeline: generate
   a new one with ``install-config``.

**"Input should be a valid ..."**
   The value has the wrong type, for example text instead of a number. See
   :doc:`reference/stage_parameters`.

**"Found unknown stages" in the log**
   A stage name in the config file is misspelled. The pipeline ignores it and continues, so
   your settings for that stage are not used.

**StageNotFoundException**
   A stage name in ``--set`` is misspelled.

**"Invalid configuration path"**
   The path in ``--set`` must start with ``parameters.``, ``pipeline.`` or
   ``global_parameters``.

**"Path ... not found in configuration yaml"**
   ``--set`` cannot change a nested setting if the config file has the stage, but not the
   group that the setting is in (such as ``run_solver_config``). Add the group to the config
   file, or start from the file written by ``install-config``.

**A stage given in** ``--stages`` **does not run**
   Check its spelling: unknown names are ignored without a warning.

**"the following arguments are required: input_ms"**
   ``--stages`` takes all the values after it, including the measurement set. Put another
   option, such as ``--output``, between them.
