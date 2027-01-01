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

- :doc:`../reference/stage_parameters`: every stage and parameter, with the default values
- :doc:`../pipeline_flow`: what each stage does, and the order in which they run
- :doc:`running_pipeline`
- :doc:`experimental_pipeline`
- :ref:`turn-output-files-on-or-off`

Prerequisites
-------------

- The pipeline is installed. See the :doc:`Installation Guide <../installation>`.
- You have a sky model file for your data, which is one of these:

  - A CSV file in the `SKA LSM format <https://developer.skao.int/projects/ska-sdp-global-sky-model/en/latest/design/lsm-file-structure.html>`_.
    See :ref:`sky-model-format` for the header it needs.
  - The GLEAM extragalactic catalogue (``gleamegc``), which you can download from
    `VizieR <https://cdsarc.cds.unistra.fr/viz-bin/cat/VIII/100>`_.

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

#. Generate the default config file with :ref:`install-config <cli-install-config>`, and open
   it in a text editor.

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

   .. note::

      For the parameters of each stage, and their allowed values, see
      :doc:`../reference/stage_parameters`.

#. Run the pipeline with the config file. See :doc:`running_pipeline`.

.. _change-settings-command-line:

Change a setting with ``--set``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``--set <path> <value>`` changes one setting without editing the config file, and takes
priority over it. The path is made of the names in the config file, joined with dots. Repeat
the option to change more settings. For example, add this to a ``run`` command:

.. code-block:: bash

   --set parameters.predict_vis.fov 10 --set pipeline.flag_gain true

``experimental`` accepts it too. With ``install-config``, the changed settings are written to
the config file.

Run only some of the stages
~~~~~~~~~~~~~~~~~~~~~~~~~~~

To run only the given stages, and turn off all the others, add ``--stages`` to the ``run``
command, before another option:

.. code-block:: bash

   --stages load_data predict_vis bandpass_calibration export_gain_table

.. _sky-model-format:

Sky model format
~~~~~~~~~~~~~~~~

An SKA LSM file must start with the catalogue metadata header lines, for example:

.. code-block:: text

   # (component_id,source_id,ra_deg,dec_deg,i_pol_jy,ref_freq_hz,epoch,a_arcsec,b_arcsec,pa_deg,spec_idx,log_spec_idx) = format
   # NUMBER_OF_COMPONENTS=1
   # CATALOGUE_METADATA_VERSION=1.0.0
   # CATALOGUE_METADATA_CATALOGUE_NAME=my_catalogue
   # CATALOGUE_METADATA_UPLOADED_AT=2026-01-01T00:00:00+00:00
   J000000-300000,,0.0,-30.0,1.5,200000000,0,0,0,0,"[-0.7]",true

It is read with ``ska-sdp-datamodels``. The ``oskar-to-ska-lsm`` and ``gleam-to-ska-lsm``
commands convert an
`OSKAR <https://ska-telescope.gitlab.io/sim/oskar/sky_model/sky_model.html#sky-model-file-fixed-format>`_
sky model or the GLEAM-EGC catalogue to this format, and write the header for you.

Verification
------------

Each run saves the settings it used in ``*.config.yaml``, in its run folder. Check that they
are the ones you expect. To find the run folder, see :doc:`verify_pipeline_outputs`.

FAQ
---

**Do I need every parameter in the config file?**
   No. A stage or parameter which is not in the file gets its default value.

**What if I set both** ``gleamfile`` **and** ``lsm_csv_path`` **?**
   ``gleamfile`` is used, and the log shows a warning.

**Are there example config files?**
   Yes, in the `configs <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/tree/main/configs>`_
   directory of the repository. Use them only as a reference, and start from the file
   written by ``install-config``, so that it matches your version of the pipeline.

   .. list-table::
      :header-rows: 1
      :widths: 35 65

      * - Config
        - Pipeline
      * - `calibrator_inst_run.yml <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/configs/calibrator_inst_run.yml>`_
        - Calibrator pipeline, ``run`` subcommand.
      * - `calibrator_inst_experimental.yml <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/configs/calibrator_inst_experimental.yml>`_
        - Calibrator pipeline, ``experimental`` subcommand, with the stages reordered and repeated.
      * - `target_inst.yaml <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/configs/target_inst.yaml>`_
        - Target complex gain pipeline.
      * - `target_ionospheric.yaml <https://gitlab.com/ska-telescope/sdp/science-pipeline-workflows/ska-sdp-instrumental-calibration/-/blob/main/configs/target_ionospheric.yaml>`_
        - Target ionospheric pipeline.

Troubleshooting
---------------

**"SkyModelMetadata.__init__() missing ... required positional arguments"**
   The SKA LSM file has no catalogue metadata header, or the header is incomplete. See
   :ref:`sky-model-format`.
