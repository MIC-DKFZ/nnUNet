import traceback
from typing import List, Type

from batchgenerators.utilities.file_and_folder_operations import join

import nnunetv2
from nnunetv2.imageio.natural_image_reader_writer import NaturalImage2DIO
from nnunetv2.imageio.nibabel_reader_writer import NibabelIO, NibabelIOWithReorient
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO, SimpleITKIOWithReorient
from nnunetv2.imageio.tif_reader_writer import Tiff3DIO
from nnunetv2.imageio.base_reader_writer import BaseReaderWriter
from nnunetv2.utilities.find_class_by_name import recursive_find_python_class

# Readers are tried in this order. The first one that supports the file ending (and can read the example file, if one
# is given) is used. Since nnU-Net 2.9.0 the default for the formats SimpleITK reads (.nii.gz, .nrrd, .mha, ...) is
# SimpleITKIOWithReorient: it reorients every image to RAS, so that all cases of a dataset have the same array
# orientation no matter how they are stored. SimpleITKIO reads them in their stored array order.
LIST_OF_IO_CLASSES = [
    NaturalImage2DIO,
    SimpleITKIOWithReorient,
    SimpleITKIO,
    Tiff3DIO,
    NibabelIO,
    NibabelIOWithReorient
]

# The order before nnU-Net 2.9.0. Plans made from a dataset fingerprint of that time use it, so that they match the
# fingerprint (see ExperimentPlanner.determine_reader_writer)
LIST_OF_IO_CLASSES_BEFORE_2_9 = [
    NaturalImage2DIO,
    SimpleITKIO,
    Tiff3DIO,
    NibabelIO,
    NibabelIOWithReorient
]


def determine_reader_writer_from_dataset_json(dataset_json_content: dict, example_file: str = None,
                                              allow_nonmatching_filename: bool = False, verbose: bool = True,
                                              io_classes: List[Type[BaseReaderWriter]] = None
                                              ) -> Type[BaseReaderWriter]:
    """
    The reader named in dataset.json (overwrite_image_reader_writer), otherwise the first of io_classes (default:
    LIST_OF_IO_CLASSES) that supports the file ending
    """
    if 'overwrite_image_reader_writer' in dataset_json_content.keys() and \
            dataset_json_content['overwrite_image_reader_writer'] != 'None':
        ioclass_name = dataset_json_content['overwrite_image_reader_writer']
        # trying to find that class in the nnunetv2.imageio module
        try:
            ret = recursive_find_reader_writer_by_name(ioclass_name)
            if verbose:
                print(f'Using {ret} reader/writer')
            return ret
        except RuntimeError:
            if verbose:
                print(f'Warning: Unable to find ioclass specified in dataset.json: {ioclass_name}')
            if verbose:
                print('Trying to automatically determine desired class')
    return determine_reader_writer_from_file_ending(dataset_json_content['file_ending'], example_file,
                                                    allow_nonmatching_filename, verbose, io_classes)


def determine_reader_writer_from_file_ending(file_ending: str, example_file: str = None, allow_nonmatching_filename: bool = False,
                                             verbose: bool = True, io_classes: List[Type[BaseReaderWriter]] = None):
    for rw in (LIST_OF_IO_CLASSES if io_classes is None else io_classes):
        if file_ending.lower() in rw.supported_file_endings:
            if example_file is not None:
                # if an example file is provided, try if we can actually read it. If not move on to the next reader
                try:
                    tmp = rw()
                    _ = tmp.read_images((example_file,))
                    if verbose:
                        print(f'Using {rw} as reader/writer')
                    return rw
                except:
                    if verbose:
                        print(f'Failed to open file {example_file} with reader {rw}:')
                    traceback.print_exc()
                    pass
            else:
                if verbose:
                    print(f'Using {rw} as reader/writer')
                return rw
        else:
            if allow_nonmatching_filename and example_file is not None:
                try:
                    tmp = rw()
                    _ = tmp.read_images((example_file,))
                    if verbose:
                        print(f'Using {rw} as reader/writer')
                    return rw
                except:
                    if verbose:
                        print(f'Failed to open file {example_file} with reader {rw}:')
                    if verbose:
                        traceback.print_exc()
                    pass
    raise RuntimeError(f"Unable to determine a reader for file ending {file_ending} and file {example_file} (file None means no file provided).")


def recursive_find_reader_writer_by_name(rw_class_name: str) -> Type[BaseReaderWriter]:
    ret = recursive_find_python_class(join(nnunetv2.__path__[0], "imageio"), rw_class_name, 'nnunetv2.imageio')
    if ret is None:
        raise RuntimeError("Unable to find reader writer class '%s'. Please make sure this class is located in the "
                           "nnunetv2.imageio module." % rw_class_name)
    else:
        return ret
