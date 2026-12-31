"""
Provides functionality for saving data from various file formats.


Example:
    ```python
    import qim3d

    # Generate synthetic blob
    synthetic_blob = qim3d.generate.volume(noise_scale = 0.015)

    qim3d.io.save("fly.tif", synthetic_blob)
    ```

    Volumes can also be saved with one file per slice:
    ```python
    import qim3d

    # Generate synthetic blob
    synthetic_blob = qim3d.generate.volume(noise_scale = 0.015)

    qim3d.io.save("slices", synthetic_blob, basename="fly-slices", sliced_dim=0)
    ```

"""

import datetime
import logging
import os

import dask.array as da
import h5py
import nibabel as nib
import numpy as np
import PIL
import tifffile
import zarr
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import UID
from pygel3d import hmesh

from qim3d.utils._misc import stringify_path

_logger = logging.getLogger(__name__)


class DataSaver:
    """
    Utility class for saving data to different file formats.

    Attributes
        replace (bool): Specifies if an existing file with identical path is replaced.
        compression (bool): Specifies if the file is saved with Deflate compression (lossless).
        basename (str): Specifies the basename for a TIFF stack saved as several files
            (only relevant for TIFF stacks).
        sliced_dim (int): Specifies the dimension that is sliced in case a TIFF stack is saved
            as several files (only relevant for TIFF stacks)

    Methods
        save_tiff(path,data): Save data to a TIFF file to the given path.
        load(path,data): Save data to the given path.

    """

    def __init__(self, **kwargs):
        """
        Initializes a new instance of the DataSaver class.

        Args:
            replace (bool, optional): Specifies if an existing file with identical path should be replaced.
                Default is False.
            compression (bool, optional): Specifies if the file should be saved with Deflate compression.
                Default is False.
            basename (str, optional): Specifies the basename for a TIFF stack saved as several files
                (only relevant for TIFF stacks). Default is None
            sliced_dim (int, optional): Specifies the dimension that is sliced in case a TIFF stack is saved
                as several files (only relevant for TIFF stacks). Default is 0, i.e., the first dimension.

        """
        self.replace = kwargs.get("replace", False)
        self.compression = kwargs.get("compression", False)
        self.basename = kwargs.get("basename")
        self.sliced_dim = kwargs.get("sliced_dim", 0)
        self.chunk_shape = kwargs.get("chunk_shape", "auto")

    def save_tiff(self, path: str | os.PathLike, data: np.ndarray):
        """
        Save data to a TIFF file to the given path.

        Args:
            path (str): The path to save file to
            data (numpy.ndarray): The data to be saved

        """
        tifffile.imwrite(path, data, compression=self.compression)

    def save_tiff_stack(self, path: str | os.PathLike, data: np.ndarray):
        """
        Save data as a TIFF stack containing slices in separate files to the given path.
        The slices will be named according to the basename plus a suffix with a zero-filled
        value corresponding to the slice number

        Args:
            path (str): The directory to save files to
            data (numpy.ndarray): The data to be saved

        """
        extension = ".tif"

        if data.ndim <= 2:
            path = os.path.join(path, self.basename, ".tif")
            self.save_tiff(path, data)
        else:
            # get number of total slices
            no_slices = data.shape[self.sliced_dim]
            # Get number of zero-fill values as the number of digits in the total number of slices
            zfill_val = len(str(no_slices))

            # Create index list
            idx = [slice(None)] * data.ndim

            # Iterate through each slice and save
            for i in range(no_slices):
                idx[self.sliced_dim] = i
                sliced = data[tuple(idx)]
                filename = self.basename + str(i).zfill(zfill_val) + extension
                filepath = os.path.join(path, filename)
                self.save_tiff(filepath, sliced)

            pattern_string = (
                filepath[: -(len(extension) + zfill_val)] + "-" * zfill_val + extension
            )

            _logger.info(
                f"Total of {no_slices} files saved following the pattern '{pattern_string}'"
            )

    def save_nifti(self, path: str | os.PathLike, data: np.ndarray):
        """
        Save data to a NIfTI file to the given path.

        Args:
            path (str): The path to save file to
            data (numpy.ndarray): The data to be saved

        """

        # Create header
        header = nib.Nifti1Header()
        header.set_data_dtype(data.dtype)

        # Create NIfTI image object
        img = nib.Nifti1Image(data, np.eye(4), header)

        # nib does automatically compress if filetype ends with .gz
        if self.compression and not path.endswith(".gz"):
            path += ".gz"
            _logger.warning(
                "File extension '.gz' is added since compression is enabled."
            )

        if not self.compression and path.endswith(".gz"):
            path = path[:-3]
            _logger.warning(
                "File extension '.gz' is ignored since compression is disabled."
            )

        # Save image
        nib.save(img, path)

    def save_vol(self, path: str | os.PathLike, data: np.ndarray):
        """
        Save data to a VOL file to the given path.

        Args:
            path (str): The path to save file to
            data (numpy.ndarray): The data to be saved

        """
        # No support for compression yet
        if self.compression:
            raise NotImplementedError(
                "Saving compressed .vol files is not yet supported"
            )

        # Create custom .vgi metadata file
        metadata = ""
        metadata += "{volume1}\n"  # .vgi organization
        metadata += "[file1]\n"  # .vgi organization
        metadata += f"Size = {data.shape[1]} {data.shape[2]} {data.shape[0]}\n"  # Swap axes to match .vol format
        metadata += f"Datatype = {str(data.dtype)}\n"  # Get datatype as string
        metadata += "Name = {}.vol\n".format(
            path.rsplit("/", 1)[-1][:-4]
        )  # Get filename without extension

        # Save metadata
        with open(path[:-4] + ".vgi", "w") as f:
            f.write(metadata)

        # Save data using numpy in binary format
        data.tofile(path[:-4] + ".vol")

    def save_h5(self, path, data):
        """
        Save data to a HDF5 file to the given path.

        Args:
            path (str): The path to save file to
            data (numpy.ndarray): The data to be saved

        """

        with h5py.File(path, "w") as f:
            f.create_dataset(
                "dataset", data=data, compression="gzip" if self.compression else None
            )

    def save_dicom(self, path: str | os.PathLike, data: np.ndarray):
        """
        Save data to a DICOM file to the given path.

        Integer and floating point data are stored with their own data type. Booleans are
        stored as uint8 and float16 as float32, since DICOM has no matching type.

        Args:
            path (str): The path to save file to
            data (numpy.ndarray): The data to be saved

        Raises:
            ValueError: If the data type cannot be stored in a DICOM file.

        """
        import pydicom

        # Convert to a little-endian type that DICOM can represent
        dtype = data.dtype.newbyteorder("<")
        if dtype == np.bool_:
            dtype = np.dtype("<u1")
        elif dtype == np.dtype("<f2"):
            dtype = np.dtype("<f4")
        elif dtype.kind not in "iu" and dtype not in (np.dtype("<f4"), np.dtype("<f8")):
            raise ValueError(f"Data type '{data.dtype}' cannot be saved as DICOM")
        bits = dtype.itemsize * 8

        # based on https://pydicom.github.io/pydicom/stable/auto_examples/input_output/plot_write_dicom.html

        # Populate required values for file meta information
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = UID("1.2.840.10008.5.1.4.1.1.2")
        file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
        file_meta.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID

        # Create the FileDataset instance (initially no data elements, but file_meta
        # supplied)
        ds = FileDataset(path, {}, file_meta=file_meta, preamble=b"\0" * 128)

        ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = pydicom.uid.generate_uid()
        ds.SeriesInstanceUID = pydicom.uid.generate_uid()
        # The patient is unknown, so these are left empty
        ds.PatientName = ""
        ds.PatientID = ""
        ds.SamplesPerPixel = 1
        ds.BitsAllocated = bits
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.Rows = data.shape[1]
        ds.Columns = data.shape[2]
        ds.NumberOfFrames = data.shape[0]
        # Set the transfer syntax
        ds.is_little_endian = True
        ds.is_implicit_VR = True

        # Set creation date/time
        dt = datetime.datetime.now()
        ds.ContentDate = dt.strftime("%Y%m%d")
        timeStr = dt.strftime("%H%M%S.%f")  # long format with micro seconds
        ds.ContentTime = timeStr
        # Needs to be here because of bug in pydicom
        ds.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian

        # Convert the data to bytes
        data_bytes = data.astype(dtype, copy=False).tobytes()
        # Add the data to the DICOM file
        if dtype == np.dtype("<f4"):
            ds.FloatPixelData = data_bytes
        elif dtype == np.dtype("<f8"):
            ds.DoubleFloatPixelData = data_bytes
        else:
            # These elements only apply to integer data
            ds.BitsStored = bits
            ds.HighBit = bits - 1
            ds.PixelRepresentation = int(dtype.kind == "i")
            # DICOM values must have an even length
            ds.PixelData = data_bytes + b"\0" * (len(data_bytes) % 2)

        ds.save_as(path)

    def save_to_zarr(self, path: str | os.PathLike, data: da.Array):
        """
        Saves a Dask array to a Zarr array on disk.

        Args:
            path (str): The path to the Zarr array on disk.
            data (dask.array.core.Array): The Dask array to be saved to disk.

        Returns:
            zarr.Array: The Zarr array saved on disk.

        """

        if isinstance(data, da.Array):
            # If the data is a Dask array, save using dask
            if self.chunk_shape:
                _logger.info("Rechunking data to shape %s", self.chunk_shape)
                data = data.rechunk(self.chunk_shape)
            _logger.info("Saving Dask array to Zarr array on disk")
            da.to_zarr(data, path, overwrite=self.replace)

        else:
            zarr.api.synchronous.save(path, data, zarr_format=3)

    def save_PIL(self, path: str | os.PathLike, data: np.ndarray):
        """
        Save data to a PIL file to the given path.

        Args:
            path (str): The path to save file to
            data (numpy.ndarray): The data to be saved

        """
        # No support for compression yet
        if self.compression and path.endswith(".png"):
            raise NotImplementedError("png does not support compression")
        elif not self.compression and path.endswith((".jpeg", ".jpg")):
            raise NotImplementedError("jpeg does not support no compression")

        # Convert to PIL image
        img = PIL.Image.fromarray(data)

        # Save image
        img.save(path)

    def save(self, path: str | os.PathLike, data: np.ndarray):
        """
        Save data to the given path.

        Args:
            path (str): The path to save file to
            data (numpy.ndarray): The data to be saved

        Raises:
            ValueError: If the provided path is an existing directory and self.basename is not provided
            ValueError: If the file format is not supported.
            ValueError: If the provided path does not exist and self.basename is not provided
            ValueError: If a file extension is not provided.
            ValueError: if a file with the specified path already exists and replace=False.

        """

        path = stringify_path(path)
        isdir = os.path.isdir(path)
        _, ext = os.path.splitext(path)

        # If path is an existing directory
        if isdir:
            # Check if this is a Zarr directory
            if ".zarr" in path:
                if self.replace:
                    return self.save_to_zarr(path, data)
                if not self.replace:
                    raise ValueError(
                        "A Zarr directory with the provided path already exists. To replace it set 'replace=True'"
                    )
            # If basename is provided, user wants to save as tiff stack
            if self.basename:
                # Save as tiff stack
                return self.save_tiff_stack(path, data)
            # If basename is not provided
            else:
                raise ValueError(
                    f"To save a stack as several TIFF files to the directory '{path}', please provide the keyword argument 'basename'. "
                    "Otherwise, to save a single file, please provide a full path with a filename and valid extension."
                )

        # If path is not an existing directory
        else:
            # If there is no file extension in path and basename is provided
            if not ext and self.basename:
                # Make directory and save as tiff stack
                os.mkdir(path)
                _logger.info("Created directory '%s'!", path)
                return self.save_tiff_stack(path, data)

            # Check if a parent directory exists
            parentdir = os.path.dirname(path) or "."
            if os.path.isdir(parentdir):
                # If there is a file extension in the path
                if ext:
                    # If there is a basename
                    if self.basename:
                        # It will be unused and the user is informed accordingly
                        _logger.info("'basename' argument is unused")
                    # Check if a file with the given path already exists
                    if os.path.isfile(path) and not self.replace:
                        raise ValueError(
                            "A file with the provided path already exists. To replace it set 'replace=True'"
                        )

                    if path.endswith((".tif", ".tiff")):
                        return self.save_tiff(path, data)
                    elif path.endswith((".nii", "nii.gz")):
                        return self.save_nifti(path, data)
                    elif path.endswith(("TXRM", "XRM", "TXM")):
                        raise NotImplementedError(
                            "Saving TXRM files is not yet supported"
                        )
                    elif path.endswith(".h5"):
                        return self.save_h5(path, data)
                    elif path.endswith((".vol", ".vgi")):
                        return self.save_vol(path, data)
                    elif path.endswith((".dcm", ".DCM")):
                        return self.save_dicom(path, data)
                    elif path.endswith(".zarr"):
                        return self.save_to_zarr(path, data)
                    elif path.endswith((".jpeg", ".jpg", ".png")):
                        return self.save_PIL(path, data)
                    else:
                        raise ValueError("Unsupported file format")
                # If there is no file extension in the path
                else:
                    raise ValueError(
                        "Please provide a file extension if you want to save as a single file."
                        " Otherwise, please provide a basename to save as a TIFF stack"
                    )
            else:
                raise ValueError(
                    f"The directory '{parentdir}' does not exist.\n"
                    "Please provide a valid directory or specify a basename if you want to save a tiff stack as several files to a folder that does not yet exist"
                )


def save(
    path: str | os.PathLike,
    data: np.ndarray,
    replace: bool = False,
    compression: bool = False,
    basename: bool = None,
    sliced_dim: int = 0,
    chunk_shape: str = "auto",
    **kwargs,
) -> None:
    """
    General-purpose function to save, export, or write 3D data to disk.

    Automatically detects the desired file format based on the filename extension.
    Supports saving entire volumes as single files or exporting them as a sequence
    of 2D slices (stack).

    **Supported Formats:**

    * **Images:** TIFF (`.tif`), standard image formats (`.png`, `.jpg`, `.bmp`, etc.)
    * **Volumes:** TIFF (`.tif`), NIfTI (`.nii`, `.nii.gz`), HDF5 (`.h5`)
    * **Cloud/Chunked:** Zarr (`.zarr`)
    * **Medical:** DICOM (`.dcm`) - *Saves as a series if a directory is provided.*

    Args:
        path (str or os.PathLike):
            The destination path. Can be a filename (e.g., `volume.tif`) or a directory
            (e.g., `slices/`) if saving a stack.
        data (numpy.ndarray or dask.array.Array):
            The 2D or 3D image data to be saved.
        replace (bool, optional):
            If `True`, overwrites the file if it already exists. If `False`, raises a
            `FileExistsError` to prevent accidental data loss.
        compression (bool, optional):
            If `True`, applies lossless compression (e.g., Deflate for HDF5/TIFF) to reduce file size.
        basename (str, optional):
            Used when saving a 3D volume as a stack of 2D files. Defines the common prefix
            for the filenames (e.g., `basename="slice"` results in `slice_000.tif`, `slice_001.tif`).
        sliced_dim (int, optional):
            The dimension along which to slice the volume when saving as a stack.
            Usually `0` (Z-axis).
        **kwargs (Any):
            Additional arguments passed to the specific backend saver.


    Raises:
        FileExistsError: If `replace=False` and the destination already exists.
        ValueError: If the file extension is not supported.

    Example:
        ```python
        import qim3d
        import numpy as np

        # Generate sample data
        vol = qim3d.generate.volume(noise_scale=0.015)

        # 1. Save as a single 3D TIFF file
        qim3d.io.save("output_volume.tif", vol)

        # 2. Save as an HDF5 file with compression
        qim3d.io.save("output_volume.h5", vol, compression=True)
        ```

    Example: Saving as a Stack of Slices
        To save a 3D volume as individual 2D images (e.g., for inspection in standard image viewers),
        provide a directory `path` and a `basename`.

        ```python
        import qim3d

        vol = qim3d.generate.volume()

        # Save as slice_000.tif, slice_001.tif, etc. inside the 'slices' folder
        qim3d.io.save("slices_folder", vol, basename="slice", sliced_dim=0)
        ```

    """

    DataSaver(
        replace=replace,
        compression=compression,
        basename=basename,
        sliced_dim=sliced_dim,
        chunk_shape=chunk_shape,
        **kwargs,
    ).save(path, data)


# def save_mesh(
#         filename: str,
#         mesh: trimesh.Trimesh
#         ) -> None:
#     """
#     Save a trimesh object to an .obj file.

#     Args:
#         filename (str or os.PathLike): The name of the file to save the mesh.
#         mesh (trimesh.Trimesh): A trimesh.Trimesh object representing the mesh.

#     Example:
#         ```python
#         import qim3d

#         vol = qim3d.generate.volume(base_shape=(32, 32, 32),
#                                   final_shape=(32, 32, 32),
#                                   noise_scale=0.05,
#                                   order=1,
#                                   gamma=1.0,
#                                   max_value=255,
#                                   threshold=0.5)
#         mesh = qim3d.mesh.from_volume(vol)
#         qim3d.io.save_mesh("mesh.obj", mesh)
#         ```
#     """
#     # Export the mesh to the specified filename
#     mesh.export(filename)


def save_mesh(filename: str, mesh: hmesh.Manifold) -> None:
    """
    Exports or saves a 3D surface mesh to a file.

    Writes the geometry of a PyGEL3D Manifold object to disk. The output format is
    determined automatically by the filename extension.

    **Supported Formats:**

    * **OBJ** (`.obj`)
    * **OFF** (`.off`)
    * **X3D** (`.x3d`)

    Args:
        filename (str or os.PathLike):
            The destination path. The extension determines the format.
        mesh (hmesh.Manifold):
            The mesh object containing the geometry to be saved.

    Example:
        ```python
        import qim3d

        # Generate a volume and extract a mesh (isosurface)
        vol = qim3d.generate.volume(noise_scale=0.05)
        mesh = qim3d.mesh.from_volume(vol)

        # Save the mesh to an OBJ file
        qim3d.io.save_mesh("surface.obj", mesh)
        ```

    """
    # Export the mesh to the specified filename
    hmesh.save(filename, mesh)
