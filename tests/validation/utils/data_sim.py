import logging
import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from string import Template

import numpy
import oskar  # pylint: disable=import-error
import pandas as pd
from arcae import table
from resources import (  # pylint: disable=import-error
    CABLE_DELAYS,
    SKY_MODEL,
    TEL_MODEL,
)
from ska_sdp_datamodels.sky_model import (
    SkyComponent,
    SkyModel,
    SkyModelMetadata,
    write_skymodel_to_lsm_csv,
)
from utils.oskar_tec_ro import run_tec_screens  # pylint: disable=import-error

from .constants import (
    CHANNEL_WIDTH_HZ,
    END_FREQ_HZ,
    EOR2_CAL_DEC,
    EOR2_CAL_RA,
    OBSERVING_TIME_MINS,
    SAMPLING_TIME_SEC,
    START_FREQ_HZ,
    TRANSIT_TIME,
)
from .generate_gaintable import (
    generate_bandpass_gaintable,
    generate_target_gaintable,
)

logger = logging.getLogger("DATA-SIM")


def add_gain_corruptions(ms_path, h5parm_path):
    """Corrupt the MS visibilities in place using the bandpass gains from
    the H5Parm, using DP3.
    """
    command = [
        "DP3",
        f"msin={ms_path}",
        "msout=.",
        "msout.datacolumn=DATA",
        "steps=[applycal]",
        "applycal.type=applycal",
        f"applycal.parmdb={h5parm_path}",
        "applycal.steps=[amplitude,phase]",
        "applycal.amplitude.correction=amplitude000",
        "applycal.phase.correction=phase000",
        "applycal.invert=false",
    ]
    logger.info("Applying gain corruptions: %s", command)
    subprocess.run(command, check=True)


def apply_gain_corrections(ms_path, h5parm_path):
    """Correct the MS visibilities in place using the bandpass gains from
    the H5Parm and beam models, using DP3.
    """
    command = [
        "DP3",
        f"msin={ms_path}",
        "msout=.",
        "msout.datacolumn=CORRECTED_DATA",
        "steps=[applybeam, applycal]",
        "applycal.type=applycal",
        f"applycal.parmdb={h5parm_path}",
        "applycal.steps=[amplitude,phase]",
        "applycal.amplitude.correction=amplitude000",
        "applycal.phase.correction=phase000",
        "applycal.invert=true",
    ]
    logger.info("Applying gain corrections: %s", command)
    subprocess.run(command, check=True)


def add_field_id_and_scan_intent_to_source(ms_path, field_id, scan_intent):
    """
    Updates the source measurement set paths to have SCAN and FIELD id
    """
    logger.info("Add field_id %s and scan_intent %s", field_id, scan_intent)
    if scan_intent is not None:
        with table(os.path.join(ms_path, "STATE"), readonly=False) as ms:
            ms.putcol(
                "OBS_MODE",
                numpy.array([scan_intent], dtype=object),
                (numpy.array([0]),),
            )

    if field_id is not None:
        with table(os.path.join(ms_path, "FIELD"), readonly=False) as ms:
            ms.putcol(
                "NAME",
                numpy.array([field_id], dtype=object),
                (numpy.array([0]),),
            )


def init_config(
    config,
    output_dir,
    *,
    ms_path,
    lsm_path,
):
    """Initialise configuration file for INST"""
    config_path = output_dir / "inst_config.yaml"
    with open(config, mode="r", encoding="utf-8") as config_template:
        template = Template(config_template.read())
        inst_config = template.safe_substitute(
            SKY_MODEL_PATH=lsm_path, MS_PATH=ms_path
        )

        with open(config_path, mode="w", encoding="utf-8") as config_file:
            config_file.write(inst_config)

    return config_path


def migrate_sky_model(sky_model_path, output_dir):
    """Migrate from oskar csv to ska-lsm format"""
    df = pd.read_csv(
        sky_model_path,
        header=None,
        comment="#",
        names=[
            "ra_deg",
            "dec_deg",
            "i_pol_jy",
            "Q_",
            "U_",
            "V_",
            "ref_freq_hz",
            "spec_idx",
            "R_",
            "a_arcsec",
            "b_arcsec",
            "pa_deg",
        ],
    )
    df["component_id"] = "OSKAR " + df.index.astype(str).str.zfill(6)
    df["spec_idx"] = df["spec_idx"].apply(
        lambda x: [x] if pd.notna(x) else [0.0]
    )
    df["log_spec_idx"] = True
    df["a_arcsec"] = df["a_arcsec"] / 2
    df["b_arcsec"] = df["b_arcsec"] / 2
    df["source_id"] = ""
    df["epoch"] = 0.0
    df = df[
        [
            "component_id",
            "source_id",
            "ra_deg",
            "dec_deg",
            "i_pol_jy",
            "ref_freq_hz",
            "epoch",
            "a_arcsec",
            "b_arcsec",
            "pa_deg",
            "spec_idx",
            "log_spec_idx",
        ]
    ]

    components = {
        row["component_id"]: SkyComponent(**row)
        for row in df.to_dict("records")
    }
    sky_model = SkyModel(
        metadata=SkyModelMetadata(
            version="1.0.0",
            catalogue_name=Path(sky_model_path).stem,
            uploaded_at=datetime.now(timezone.utc).isoformat(),
            description="Converted from OSKAR sky model for validation",
        ),
        components=components,
    )

    lsm_path = os.path.join(output_dir, "local_sky_model.csv")
    write_skymodel_to_lsm_csv(sky_model, lsm_path)

    return lsm_path


def generate_calibrator_data(output_dir, field_id, scan_intent, corrupt=False):
    """Generate calibrator data"""

    transit_time = datetime.fromisoformat(TRANSIT_TIME)
    start_time = transit_time - timedelta(minutes=0.5)
    num_times = int(numpy.floor(60 / SAMPLING_TIME_SEC))

    num_channels = int(
        numpy.floor((END_FREQ_HZ - START_FREQ_HZ) / CHANNEL_WIDTH_HZ)
    )

    ms_name = "corrupted_visibility.ms" if corrupt else "test_visibility.ms"
    ms_path = os.path.join(output_dir, ms_name)

    tel_model = TEL_MODEL
    corrupted_tel_model = None

    if corrupt:
        corrupted_tel_model = Path(output_dir) / "corrupted_tel_model.tm"

        shutil.copytree(TEL_MODEL, corrupted_tel_model)
        (corrupted_tel_model / "cable_length_error.txt").symlink_to(
            Path(CABLE_DELAYS).resolve()
        )

        tel_model = corrupted_tel_model

    sim_params = {
        "simulator/double_precision": True,
        "simulator/use_gpus": False,
        "simulator/max_sources_per_chunk": 2000,
        "simulator/keep_log_file": True,
        "simulator/write_status_to_log_file": True,
        "observation/phase_centre_ra_deg": EOR2_CAL_RA,
        "observation/phase_centre_dec_deg": EOR2_CAL_DEC,
        "observation/start_frequency_hz": START_FREQ_HZ,
        "observation/num_channels": num_channels,
        "observation/frequency_inc_hz": CHANNEL_WIDTH_HZ,
        "observation/start_time_utc": str(start_time),
        "observation/length": OBSERVING_TIME_MINS * 60,
        "observation/num_time_steps": num_times,
        "telescope/input_directory": tel_model,
        "telescope/normalise_beams_at_phase_centre": False,
        "telescope/aperture_array/array_pattern/normalise": True,
        "interferometer/channel_bandwidth_hz": CHANNEL_WIDTH_HZ,
        "interferometer/time_average_sec": SAMPLING_TIME_SEC,
        "interferometer/max_time_samples_per_block": 8,
        "interferometer/max_channels_per_block": num_channels,
        "interferometer/ms_filename": ms_path,
        "interferometer/ms_dish_diameter": 38,
    }

    logger.info(
        "Starting data generation for integration test with parameters %s.",
        sim_params,
    )
    logger.info("Data generation will take some time")
    settings = oskar.SettingsTree("oskar_sim_interferometer")
    settings.from_dict(sim_params)
    sim = oskar.Interferometer(settings=settings)

    sky = oskar.Sky()
    sky_composite = sky.load(SKY_MODEL)
    sim.set_sky_model(sky_composite)

    sim.run()
    add_field_id_and_scan_intent_to_source(ms_path, field_id, scan_intent)

    if corrupt:
        h5parm_path = generate_bandpass_gaintable(output_dir, start_time)
        add_gain_corruptions(ms_path, h5parm_path)

    logger.info("Finished data generation, MS path: %s", ms_path)

    if corrupted_tel_model is not None:
        shutil.rmtree(corrupted_tel_model)

    return ms_path


def generate_target_data(
    output_dir, field_id, scan_intent, corrupt=False, tec_screen=False
):
    """Generate calibrator data"""

    transit_time = datetime.fromisoformat(TRANSIT_TIME)
    start_time = transit_time - timedelta(minutes=0.5)
    num_times = int(numpy.floor(60 / SAMPLING_TIME_SEC))

    num_channels = int(
        numpy.floor((END_FREQ_HZ - START_FREQ_HZ) / CHANNEL_WIDTH_HZ)
    )

    ms_name = "corrupted_visibility.ms" if corrupt else "test_visibility.ms"
    ms_path = os.path.join(output_dir, ms_name)

    tel_model = TEL_MODEL
    corrupted_tel_model = None

    sim_params = {
        "simulator/double_precision": True,
        "simulator/use_gpus": False,
        "simulator/max_sources_per_chunk": 2000,
        "simulator/keep_log_file": True,
        "simulator/write_status_to_log_file": True,
        "observation/phase_centre_ra_deg": EOR2_CAL_RA,
        "observation/phase_centre_dec_deg": EOR2_CAL_DEC,
        "observation/start_frequency_hz": START_FREQ_HZ,
        "observation/num_channels": num_channels,
        "observation/frequency_inc_hz": CHANNEL_WIDTH_HZ,
        "observation/start_time_utc": str(start_time),
        "observation/length": OBSERVING_TIME_MINS * 60,
        "observation/num_time_steps": num_times,
        "telescope/input_directory": tel_model,
        "telescope/normalise_beams_at_phase_centre": False,
        "telescope/aperture_array/array_pattern/normalise": True,
        "interferometer/channel_bandwidth_hz": CHANNEL_WIDTH_HZ,
        "interferometer/time_average_sec": SAMPLING_TIME_SEC,
        "interferometer/max_time_samples_per_block": 8,
        "interferometer/max_channels_per_block": num_channels,
        "interferometer/ms_filename": ms_path,
        "interferometer/ms_dish_diameter": 38,
    }

    if tec_screen:

        tec_screen_path = os.path.join(output_dir, "tec_screen.fits")

        run_tec_screens(tec_screen_path)

        logger.info("TEC screen generation finished.")

        logger.info(f"Using TEC screen: {tec_screen_path}")
        sim_params["telescope/ionosphere_screen_type"] = "External"
        sim_params["telescope/external_tec_screen/input_fits_file"] = (
            tec_screen_path
        )

    logger.info(
        "Starting data generation for integration test with parameters %s.",
        sim_params,
    )
    logger.info("Data generation will take some time")
    settings = oskar.SettingsTree("oskar_sim_interferometer")
    settings.from_dict(sim_params)
    sim = oskar.Interferometer(settings=settings)

    sky = oskar.Sky()
    sky_composite = sky.load(SKY_MODEL)
    sim.set_sky_model(sky_composite)

    sim.run()
    add_field_id_and_scan_intent_to_source(ms_path, field_id, scan_intent)

    if corrupt:
        h5parm_path = generate_target_gaintable(output_dir, start_time)
        add_gain_corruptions(ms_path, h5parm_path)

    logger.info("Finished data generation, MS path: %s", ms_path)

    if corrupted_tel_model is not None:
        shutil.rmtree(corrupted_tel_model)

    return ms_path
