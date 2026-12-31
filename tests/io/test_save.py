import hashlib
import os
import re
import tempfile

import numpy as np
import pydicom
import pytest

import qim3d


def test_image_exist():
    # Create random test image
    test_image = np.random.randint(0, 256, (100, 100, 100), "uint8")

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "test_image.tif")

        # Save to temporary directory
        qim3d.io.save(image_path, test_image)

        # Assert that test image has been saved
        assert os.path.exists(image_path)


def test_compression():
    # Get test image (should not be random in order for compression to function)
    test_image = qim3d.examples.bone_128x128x128

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "test_image.tif")
        compressed_image_path = os.path.join(temp_dir, "compressed_test_image.tif")

        # Save to temporary directory with and without compression
        qim3d.io.save(image_path, test_image)
        qim3d.io.save(compressed_image_path, test_image, compression=True)

        # Compute file sizes
        file_size = os.path.getsize(image_path)
        compressed_file_size = os.path.getsize(compressed_image_path)

        # Assert that compressed file size is smaller than non-compressed file size
        assert compressed_file_size < file_size


def test_image_matching():
    # Create random test image
    original_image = np.random.randint(0, 256, (100, 100, 100), "uint8")

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "original_image.tif")

        # Save to temporary directory
        qim3d.io.save(image_path, original_image)

        # Load from temporary directory
        saved_image = qim3d.io.load(image_path)

        # Get hashes
        original_hash = calculate_image_hash(original_image)
        saved_hash = calculate_image_hash(saved_image)

        # Assert that original image is identical to saved_image
        assert original_hash == saved_hash


def test_compressed_image_matching():
    # Get test image (should not be random in order for compression to function)
    original_image = qim3d.examples.bone_128x128x128

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "original_image.tif")

        # Save to temporary directory
        qim3d.io.save(image_path, original_image, compression=True)

        # Load from temporary directory
        saved_image_compressed = qim3d.io.load(image_path)

        # Get hashes
        original_hash = calculate_image_hash(original_image)
        compressed_hash = calculate_image_hash(saved_image_compressed)

        # Assert that original image is identical to saved_image
        assert original_hash == compressed_hash


def test_file_replace():
    # Create random test image
    test_image1 = np.random.randint(0, 256, (100, 100, 100), "uint8")
    test_image2 = np.random.randint(0, 256, (100, 100, 100), "uint8")

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "test_image.tif")

        # Save first test image to temporary directory
        qim3d.io.save(image_path, test_image1)
        # Get hash
        hash1 = calculate_image_hash(qim3d.io.load(image_path))

        # Replace existing file
        qim3d.io.save(image_path, test_image2, replace=True)
        # Get hash again
        hash2 = calculate_image_hash(qim3d.io.load(image_path))

        # Assert that the file was modified by checking if the second modification time is newer than the first
        assert hash1 != hash2


def test_file_already_exists():
    # Create random test image
    test_image1 = np.random.randint(0, 256, (100, 100, 100), "uint8")
    test_image2 = np.random.randint(0, 256, (100, 100, 100), "uint8")

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "test_image.tif")

        # Save first test image to temporary directory
        qim3d.io.save(image_path, test_image1)

        with pytest.raises(
            ValueError,
            match="A file with the provided path already exists. To replace it set 'replace=True'",
        ):
            # Try to save another image to the existing path
            qim3d.io.save(image_path, test_image2)


def test_no_file_ext():
    # Create random test image
    test_image = np.random.randint(0, 256, (100, 100, 100), "uint8")

    # Create filename without extension
    filename = "test_image"

    message = "Please provide a file extension if you want to save as a single file. Otherwise, please provide a basename to save as a TIFF stack"

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, filename)

        with pytest.raises(ValueError, match=message):
            # Try to save the test image to a path witout file extension
            qim3d.io.save(image_path, test_image)


def test_folder_doesnt_exist():
    # Create random test image
    test_image = np.random.randint(0, 256, (100, 100, 100), "uint8")

    # Create invalid path
    invalid_path = os.path.join("this", "path", "doesnt", "exist.tif")

    # message = f'The directory {re.escape(os.path.dirname(invalid_path))} does not exist. Please provide a valid directory'
    message = f"""The directory '{re.escape(os.path.dirname(invalid_path))}' does not exist.\nPlease provide a valid directory or specify a basename if you want to save a tiff stack as several files to a folder that does not yet exist"""

    with pytest.raises(ValueError, match=message):
        # Try to save test image to an invalid path
        qim3d.io.save(invalid_path, test_image)


def test_unsupported_file_format():
    # Create random test image
    test_image = np.random.randint(0, 256, (100, 100, 100), "uint8")

    # Create filename with unsupported format
    filename = "test_image.unsupported"
    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, filename)

        with pytest.raises(ValueError, match="Unsupported file format"):
            # Try to save test image with an unsupported file extension
            qim3d.io.save(image_path, test_image)


def test_no_basename():
    # Create random test image
    test_image = np.random.randint(0, 256, (100, 100, 100), "uint8")

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        message = f"""To save a stack as several TIFF files to the directory '{re.escape(temp_dir)}', please provide the keyword argument 'basename'. Otherwise, to save a single file, please provide a full path with a filename and valid extension."""

        with pytest.raises(ValueError, match=message):
            # Try to save test image to an existing directory (indicating
            # that you want to save as several files) without providing a basename
            qim3d.io.save(temp_dir, test_image)


def test_mkdir_tiff_stack():
    # Create random test image
    test_image = np.random.randint(0, 256, (10, 100, 100), "uint8")

    # create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        # Define a folder that does not yet exist
        path2save = os.path.join(temp_dir, "tempfolder")

        # Save to this folder with a basename
        qim3d.io.save(path2save, test_image, basename="test")

        # Assert that folder is created
        assert os.path.isdir(path2save)


def test_tiff_stack_naming():
    # Create random test image
    test_image = np.random.randint(0, 256, (10, 100, 100), "uint8")

    # Define expected filenames
    basename = "test"
    expected_filenames = [
        basename + str(i).zfill(2) + ".tif" for i, _ in enumerate(test_image)
    ]

    # create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        qim3d.io.save(temp_dir, test_image, basename=basename)

        assert expected_filenames == sorted(os.listdir(temp_dir))


def test_tiff_stack_slicing_dim():
    # Create random test image where the three dimensions are not the same length
    test_image = np.random.randint(0, 256, (5, 10, 15), "uint8")

    with tempfile.TemporaryDirectory() as temp_dir:
        # Iterate thorugh all three dims and save the image as slices in
        # each dimension in separate folder and assert the number of files
        # match the shape of the image
        for dim in range(3):
            path2save = os.path.join(temp_dir, "dim" + str(dim))
            qim3d.io.save(path2save, test_image, basename="test", sliced_dim=dim)
            assert len(os.listdir(path2save)) == test_image.shape[dim]


def test_tiff_save_load():
    # Create random test image
    original_image = qim3d.examples.bone_128x128x128

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "test_image.tif")

        # Save to temporary directory
        qim3d.io.save(image_path, original_image)

        # Load from temporary directory
        saved_image = qim3d.io.load(image_path)

        # Get hashes
        original_hash = calculate_image_hash(original_image)
        saved_hash = calculate_image_hash(saved_image)

        # Assert that original image is identical to saved_image
        assert original_hash == saved_hash


def test_vol_save_load():
    # Create random test image
    original_image = qim3d.examples.bone_128x128x128

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "test_image.vol")

        # Save to temporary directory
        qim3d.io.save(image_path, original_image)

        # Load from temporary directory
        saved_image = qim3d.io.load(image_path)

        # Get hashes
        original_hash = calculate_image_hash(original_image)
        saved_hash = calculate_image_hash(saved_image)

        # Assert that original image is identical to saved_image
        assert original_hash == saved_hash


def test_pil_save_load():
    # Create random test image
    original_image = qim3d.examples.bone_128x128x128[0]

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path_png = os.path.join(temp_dir, "test_image.png")
        image_path_jpg = os.path.join(temp_dir, "test_image.jpg")

        # Save to temporary directory
        qim3d.io.save(image_path_png, original_image)
        qim3d.io.save(image_path_jpg, original_image, compression=True)

        # Load from temporary directory
        saved_image_png = qim3d.io.load(image_path_png)
        saved_image_jpg = qim3d.io.load(image_path_jpg)

        # Get hashes
        original_hash = calculate_image_hash(original_image)
        saved_png_hash = calculate_image_hash(saved_image_png)

        # Assert that original image is identical to saved_image
        assert original_hash == saved_png_hash

        # jpg is lossy so the hashes will not match, checks that the image is the same size and similar values
        assert original_image.shape == saved_image_jpg.shape


def test_nifti_save_load():
    # Create random test image
    original_image = qim3d.examples.bone_128x128x128

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "test_image.nii")
        image_path_compressed = os.path.join(temp_dir, "test_image_compressed.nii.gz")

        # Save to temporary directory
        qim3d.io.save(image_path, original_image)
        qim3d.io.save(image_path_compressed, original_image, compression=True)

        # Load from temporary directory
        saved_image = qim3d.io.load(image_path)
        saved_image_compressed = qim3d.io.load(image_path_compressed)

        # Get hashes
        original_hash = calculate_image_hash(original_image)
        saved_hash = calculate_image_hash(saved_image)
        saved_compressed_hash = calculate_image_hash(saved_image_compressed)

        # Assert that original image is identical to saved_image
        assert original_hash == saved_hash
        assert original_hash == saved_compressed_hash

        # Compute file sizes
        file_size = os.path.getsize(image_path)
        compressed_file_size = os.path.getsize(image_path_compressed)

        # Assert that compressed file size is smaller than non-compressed file size
        assert compressed_file_size < file_size


def test_h5_save_load():
    # Create random test image
    original_image = qim3d.examples.bone_128x128x128

    # Create temporary directory
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "test_image.h5")
        image_path_compressed = os.path.join(temp_dir, "test_image_compressed.nii.gz")

        # Save to temporary directory
        qim3d.io.save(image_path, original_image)
        qim3d.io.save(image_path_compressed, original_image, compression=True)

        # Load from temporary directory
        saved_image = qim3d.io.load(image_path)
        saved_image_compressed = qim3d.io.load(image_path_compressed)

        # Get hashes
        original_hash = calculate_image_hash(original_image)
        saved_hash = calculate_image_hash(saved_image)
        saved_compressed_hash = calculate_image_hash(saved_image_compressed)

        # Assert that original image is identical to saved_image
        # Assert that original image is identical to saved_image
        assert original_hash == saved_hash
        assert original_hash == saved_compressed_hash

        # Compute file sizes
        file_size = os.path.getsize(image_path)
        compressed_file_size = os.path.getsize(image_path_compressed)

        # Assert that compressed file size is smaller than non-compressed file size
        assert compressed_file_size < file_size


def calculate_image_hash(image):
    image_bytes = image.tobytes()
    hash_object = hashlib.md5(image_bytes)
    return hash_object.hexdigest()


@pytest.mark.parametrize(
    ("dtype", "saved_dtype"),
    [
        ("uint8", "uint8"),
        ("int8", "int8"),
        ("uint16", "uint16"),
        ("int16", "int16"),
        ("uint32", "uint32"),
        ("int32", "int32"),
        ("uint64", "uint64"),
        ("int64", "int64"),
        ("float32", "float32"),
        ("float64", "float64"),
        ("bool", "uint8"),
        ("float16", "float32"),
        (">i2", "int16"),
        (">f4", "float32"),
    ],
)
def test_dicom_keeps_values_and_dtype(tmp_path, dtype, saved_dtype):
    if np.dtype(dtype).kind == "f":
        volume = np.linspace(-1.5, 2.5, 45)
    elif np.dtype(dtype).kind == "b":
        volume = np.arange(45) % 2
    else:
        info = np.iinfo(dtype)
        volume = np.array([info.min, info.max, *range(43)], dtype=dtype)
    # An odd number of values, so that 8-bit data has to be padded
    volume = volume.astype(dtype).reshape(3, 3, 5)
    path = tmp_path / "volume.dcm"

    qim3d.io.save(path, volume)
    loaded = qim3d.io.load(path)

    assert loaded.dtype == np.dtype(saved_dtype)
    np.testing.assert_array_equal(loaded, volume)


def test_dicom_metadata_is_not_example_data(tmp_path):
    volume = np.zeros((2, 3, 4), dtype="uint8")
    for name in ("a.dcm", "b.dcm"):
        qim3d.io.save(tmp_path / name, volume)
    a, b = (pydicom.dcmread(tmp_path / name) for name in ("a.dcm", "b.dcm"))

    assert a.PatientName == ""
    assert a.PatientID == ""
    assert a.SOPInstanceUID == a.file_meta.MediaStorageSOPInstanceUID
    for keyword in ("SOPInstanceUID", "StudyInstanceUID", "SeriesInstanceUID"):
        assert a[keyword].value != b[keyword].value


def test_dicom_unsupported_dtype(tmp_path):
    path = tmp_path / "volume.dcm"
    with pytest.raises(ValueError, match="complex64"):
        qim3d.io.save(path, np.zeros((2, 3, 4), dtype="complex64"))
    assert not path.exists()
