# Command line interface
The library also includes a command line interface for easy access to some functionalities, and the convenience of using qim3d directly from your terminal.

This offers quick interactions, making it ideal for tasks that require efficiency or when certain functionalities need to run on a server.

!!! Example
    ``` title="Command"
    qim3d viz --method k3d bone_128x128x128.tif
    ```
    ![k3d volume visualizer](../assets/screenshots/viz-k3d.png)

## Data visualization
The command line interface also allows you to easily visualize data.

### `qim3d viz`
!!! quote "Reference"
    Volumetric visualization uses [Volume Explorer](https://www.npmjs.com/package/@qim3d/volume-explorer) and [K3D](https://github.com/K3D-tools/K3D-jupyter).

You can launch volumetric visualizations directly from the command line. By default, it will launch the `volume-explorer`, but `k3d` can be selected by passing the argument `--method k3d`.

!!! info
    If `volume-explorer` is not installed, you will be prompted for automatic installation via the `qim3d` library. Alternatively, you can install it yourself with `npm install -g @qim3d/volume-explorer`.

| Argument         | Description     |
| ---------------- | --------------- |
| `source`         | Path to the volume file or OME-Zarr store (any image format supported by `qim3d.io.load()`). |
| `-m`, `--method` | Visualization method: `volume-explorer` (default) or `k3d`. |
| `--destination`  | Custom `.html` file to be saved when using `k3d`. By default, `k3d.html` is saved. An file is aways saved when calling `k3d`. |
| `--no-browser`   | Prevent the file from opening automatically when finished.|


!!! Example "Visualization of a OME-Zarr store"
    ``` title="Command"
    qim3d viz Okinawa_Foram_1.zarr/
    ```

    ``` title="Output"
    Serving directory '/home/fima/Notebooks/Qim3d'
    http://localhost:8042/

    Visualization url:
    http://localhost:4173/?src=http://localhost:8042/Okinawa_Foram_1.zarr
    ```

    A new tab in the default browser will be open with the visualization:

    ![volume-explorer](../../assets/screenshots/volume-explorer.avif)

!!! Example "Example using k3d"
    ``` title="Command"
    qim3d viz blobs_256x256x256.tif --method k3d
    ```

    ``` title="Output"
    Loading data from cement_128x128x128.tif
    Loading: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2.02MB/2.02MB  [00:00<00:00, 936MB/s]
    Volume using 2.0 MB of memory

    System memory:
    • Total.: 31.0 GB
    • Used..: 18.8 GB (60.8%)
    • Free..: 12.1 GB (39.2%)
    Done, volume shape: (128, 128, 128)

    Generating k3d plot...
    Done, plot available at <k3d.html>
    Opening in default browser...

    ```
    And a new tab will be opened in the default browser with the interactive k3d plot:

    ![CLI k3d](../../assets/screenshots/CLI-k3d.png){ width="512" }

Or an specific path for destination can be used. We can also choose to not open the browser:

!!! Example
    ```
    qim3d viz cement_128x128x128.tif --destination my_plot.html --no-browser

    ```

    ``` title="Output"
    Loading data from cement_128x128x128.tif
    Loading: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 2.02MB/2.02MB  [00:00<00:00, 909MB/s]
    Volume using 2.0 MB of memory

    System memory:
    • Total.: 31.0 GB
    • Used..: 18.9 GB (61.1%)
    • Free..: 12.0 GB (38.9%)
    Done, volume shape: (128, 128, 128)

    Generating k3d plot...
    Done, plot available at <my_plot.html>

    ```

    This writes to disk the `my_plot.html` file.

## File preview
File previewing can also be done directly from the command line interface to preview 3D structure or 2D images.

###  `qim3d preview`
| Arguments | Description |
| --------- | ----------- |
| `--axis` | Specifies from which axis the slice will be taken. If the object is 2D image, then this is ignored. Defaults to 0.|
| `--slice` | Specifies which slice will be displayed. If the number exceeds number of slices, the last one is taken. Defaults to the middle slice.|
| `--resolution` | How many characters will be used to display the image in command line. Defaults to 80.|
| `--absolute_values` |If values are low the image might be just black square. By default maximum value is set to 255. This flag turns this behaviour off.|

!!! Example
    ``` title="Command"
    qim3d preview blobs_256x256x256.tif
    ```

    ![CLI k3d](../../assets/preview/default.png){ width="512" }

!!! Example
    ``` title="Command"
    qim3d preview blobs_256x256x256.tif --resolution 30
    ```

    ![CLI k3d](../../assets/preview/res30.png){ width="512" }

!!! Example
    ``` title="Command"
    qim3d preview blobs_256x256x256.tif --resolution 50 --axis 1
    ```

    ![CLI k3d](../../assets/preview/axis1.png){ width="512" }

!!! Example
    ``` title="Command"
    qim3d preview blobs_256x256x256.tif --resolution 50 --axis 2 --slice 0
    ```

    ![CLI k3d](../../assets/preview/relativeIntensity.png){ width="512" }

!!! Example
    ``` title="Command"
    qim3d preview qim_logo.png --resolution 40
    ```

    ![CLI k3d](../../assets/preview/qimLogo.png){ width="512" }
