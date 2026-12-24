import os
import random
import string
import tempfile
import warnings
from logging import error
from posixpath import supports_unicode_filenames

import numpy as np
import pyacvd
import pyvista as pv
import SimpleITK as sitk
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

import pymskt
import pymskt.mesh.io as io
from pymskt.image import crop_bone_based_on_width, read_nrrd
from pymskt.image.main import apply_transform_retain_array
from pymskt.mesh import createMesh
from pymskt.mesh.createMesh import create_surface_mesh
from pymskt.mesh.meshCartilage import (
    break_cartilage_into_superficial_deep,
    extract_articular_surface,
)
from pymskt.mesh.meshRegistration import cpd_register, get_icp_transform, non_rigidly_register
from pymskt.mesh.meshTools import (
    boolean_vtkbool,
    compute_assd_between_point_clouds,
    consistent_normals,
    decimate_mesh_pcu,
    fix_mesh,
    gaussian_smooth_surface_scalars,
    get_cartilage_properties_at_points,
    get_distance_other_surface_at_points,
    get_distance_other_surface_at_points_along_unit_vector,
    get_largest_connected_component,
    get_mesh_edge_lengths,
    get_mesh_physical_point_coords,
    orient_surface,
    pcu_sdf,
    rand_sample_pts_mesh,
    resample_surface,
    sanitize_for_boolean,
    smooth_scalars_from_second_mesh_onto_base,
    transfer_mesh_scalars_get_weighted_average_n_closest,
    vtk_extract_largest,
    vtk_sdf,
)
from pymskt.mesh.meshTransform import (
    SitkVtkTransformer,
    apply_transform,
    break_versor_into_center_rotate_translate_transforms,
    create_transform,
    get_versor_from_transform,
)
from pymskt.mesh.utils import as_mesh, vtk_deep_copy
from pymskt.utils import copy_image_transform_to_mesh, safely_delete_tmp_file

# import pyfocusr     # MAKE THIS AN OPTIONAL IMPORT?


class Mesh(pv.PolyData):
    """
    An object to contain surface meshes for musculoskeletal anatomy. Includes helper
    functions to build surface meshes, to process them, and to save them.
    Here are parameters and attributes relevant to Mesh class,
    but not to the parent pyvista.PolyData class that it inherits from.

    Parameters
    ----------
    mesh : vtk.vtkPolyData, optional
        vtkPolyData object that is basis of surface mesh, by default None
    seg_image : SimpleITK.Image, optional
        Segmentation image that can be used to create surface mesh - used
        instead of mesh, by default None
    path_seg_image : str, optional
        Path to a medical image (.nrrd) to load and create mesh from,
        by default None
    label_idx : int, optional
        Label of anatomy of interest, by default None
    min_n_pixels : int, optional
        All islands smaller than this size are dropped, by default 5000


    Attributes
    ----------
    _mesh : vtk.vtkPolyData
        Item passed from __init__, or created during life of class.
        This is the main surface mesh of this class.
    _seg_image : SimpleITK.Image
        Segmentation image that can be used to create mesh. This is optional.
    path_seg_image : str
        Path to medical image (.nrrd) that can be loaded to create `_seg_image`
        and then creat surface mesh `_mesh`
    label_idx : int
        Integer of anatomy to create surface mesh from `_seg_image`
    min_n_pixels : int
        Minimum number of pixels for an isolated island of a segmentation to be
        retained
    list_applied_transforms : list
        A list of transformations applied to a surface mesh.
        This list allows for undoing of most recent transform, or undoing
        all of them by iterating over the list in reverse.

    Methods
    ----------

    """

    def __init__(
        self,
        mesh=None,
        seg_image=None,
        path_seg_image=None,
        label_idx=None,
        min_n_pixels=5000,
        **kwargs,
    ):
        """
        Initialize Mesh class
        Below are parameters relevant to Mesh class,
        but not to the parent pyvista.PolyData class.
        Parameters
        ----------
        mesh : vtk.vtkPolyData, optional
            vtkPolyData object that is basis of surface mesh, by default None
        seg_image : SimpleITK.Image, optional
            Segmentation image that can be used to create surface mesh - used
            instead of mesh, by default None
        path_seg_image : str, optional
            Path to a medical image (.nrrd) to load and create mesh from,
            by default None
        label_idx : int, optional
            Label of anatomy of interest, by default None
        min_n_pixels : int, optional
            All islands smaller than this size are dropped, by default 5000
        """
        # Initialize parent PolyData
        super().__init__(mesh, deep=True, **kwargs)
        # Store additional attributes
        self._seg_image = seg_image
        self._path_seg_image = path_seg_image
        self._label_idx = label_idx
        self._min_n_pixels = min_n_pixels
        self._mesh_scalars = []
        self._list_applied_transforms = []

        # Note: scalar_names and n_scalars are now computed properties

    def copy(self, deep=True):
        """
        Create a copy of the mesh object.

        Returns
        -------
        Mesh
            A copy of the mesh object
        """

        # Create a new Mesh object from the copied PolyData to preserve Mesh type
        polydata_copy = super().copy(deep=deep)
        copy_ = Mesh(polydata_copy)

        # Copy over custom attributes
        copy_._seg_image = self._seg_image
        copy_._path_seg_image = self._path_seg_image
        copy_._label_idx = self._label_idx
        copy_._min_n_pixels = self._min_n_pixels
        copy_._list_applied_transforms = (
            self._list_applied_transforms.copy() if deep else self._list_applied_transforms
        )

        return copy_

    def read_seg_image(self, path_seg_image=None):
        """
        Read segmentation image from disk. Must be a single file (e.g., nrrd, 3D dicom)

        Parameters
        ----------
        path_seg_image : str, optional
            Path to the medical image file to be loaded in, by default None

        Raises
        ------
        Exception
            If path_seg_image does not exist, exception is raised.
        """
        # If passing new location/seg image name, then update variables.
        if path_seg_image is not None:
            self._path_seg_image = path_seg_image

        # If seg image location / name exist, then load image else raise exception
        if self._path_seg_image is not None:
            self._seg_image = sitk.ReadImage(self._path_seg_image)
        else:
            raise Exception("No file path (self._path_seg_image) provided.")

    def create_mesh(
        self,
        smooth_image=True,
        smooth_image_var=0.3125 / 2,
        marching_cubes_threshold=0.5,
        label_idx=None,
        min_n_pixels=None,
        set_seg_border_to_zeros=True,
        use_discrete_marching_cubes=None,
        crop_to_label=True,
    ):
        """
        Create a surface mesh from the classes `_seg_image`. If `_seg_image`
        does not exist, then read it in using `read_seg_image`.

        Parameters
        ----------
        smooth_image : bool, optional
            Should the `_seg_image` be gaussian filtered, by default True
        smooth_image_var : float, optional
            Variance of gaussian filter to apply to `_seg_image`, by default 0.3125/2
        marching_cubes_threshold : float, optional
            Threshold contour level to create surface mesh on, by default 0.5
        label_idx : int, optional
            Label value / index to create mesh from, by default None
        min_n_pixels : int, optional
            Minimum number of continuous pixels to include segmentation island
            in the surface mesh creation, by default None
        crop_to_label : bool, optional
            Smooth and mesh only the bounding box of the label (plus a margin covering the
            Gaussian kernel) instead of the whole volume, by default True. The mesh is
            identical; see `pymskt.mesh.createMesh.create_surface_mesh`.

        Raises
        ------
        Exception
            If the total number of pixels segmentated (`n_pixels_labelled`) is
            < `min_n_pixels` then there is no object in the image.
        Exception
            If no `_seg_image` and no `label_idx` then we don't know what tissue to create the
            surface mesh from.
        Exception
            If no `_seg_image` or `path_seg_image` then we have no image to create mesh from.
        """

        # use_discrete_marching_cubes is deprecated
        if use_discrete_marching_cubes is not None:
            warnings.warn(
                "use_discrete_marching_cubes is deprecated and is not doing anything.",
                DeprecationWarning,
            )

        # allow assigning label idx during mesh creation step.
        if label_idx is not None:
            self._label_idx = label_idx

        if self._seg_image is None:
            self.read_seg_image()

        # Ensure the image has a certain number of pixels with the label of interest, otherwise there might be an issue.
        if min_n_pixels is None:
            min_n_pixels = self._min_n_pixels
        seg_view = sitk.GetArrayViewFromImage(self._seg_image)
        n_pixels_labelled = np.sum(seg_view == self._label_idx)

        if n_pixels_labelled < min_n_pixels:
            raise Exception(
                "The mesh does not exist in this segmentation!, only {} pixels detected, threshold # is {}".format(
                    n_pixels_labelled, self._min_n_pixels
                )
            )
        tmp_filename = "".join(random.choice(string.ascii_lowercase) for i in range(10)) + ".nrrd"
        mesh_ = create_surface_mesh(
            self._seg_image,
            self._label_idx,
            smooth_image_var,
            loc_tmp_save=tempfile.gettempdir(),
            tmp_filename=tmp_filename,
            mc_threshold=marching_cubes_threshold,
            filter_binary_image=smooth_image,
            set_seg_border_to_zeros=set_seg_border_to_zeros,
            crop_to_label=crop_to_label,
            # use_discrete_marching_cubes=use_discrete_marching_cubes,
        )
        self.deep_copy(mesh_)

        safely_delete_tmp_file(tempfile.gettempdir(), tmp_filename)

    def save_mesh(self, filepath, write_binary=False):
        """
        Save the surface mesh from this class to disk.

        Parameters
        ----------
        filepath : str
            Location & filename to save the surface mesh (vtk.vtkPolyData) to.
        write_binary : bool, optional
            Should the mesh be saved as a binary or ASCII format, by default False
        """
        io.write_vtk(self, filepath, write_binary=write_binary)

    def fix_mesh(
        self,
        method="meshfix",
        treat_as_single_component=False,
        resolution=50_000,
        project_onto_surface=True,
        verbose=True,
    ):
        """
        Fix the surface mesh by removing duplicate points and cells.

        Parameters
        ----------
        method : str, optional
            Method to use to fix the mesh, by default 'meshfix'
        resolution : int, optional
            Resolution to use if pcu watertight method is used, by default 50000
        verbose : bool, optional
            Should the function print out information about the mesh fixing
            process, by default True
        """
        mesh_ = fix_mesh(
            self.copy(),
            method=method,
            treat_as_single_component=treat_as_single_component,
            resolution=resolution,
            project_onto_surface=project_onto_surface,
            verbose=verbose,
        )
        self.deep_copy(mesh_)

    def consistent_faces(self):
        """
        Make the faces of the mesh consistent.
        """
        mesh_ = consistent_normals(self)
        self.deep_copy(mesh_)

    def decimate(self, percent_orig_faces=0.5):
        """
        Decimate the mesh to reduce the number of faces/points.
        """
        mesh_ = decimate_mesh_pcu(self.copy(), percent_orig_faces=percent_orig_faces)
        self.deep_copy(mesh_)

    def get_largest(self):
        """
        Get the largest connected component of the mesh.
        """
        print(self.n_points)
        mesh_ = get_largest_connected_component(self)
        print(mesh_.n_points)
        self.deep_copy(mesh_)

    def rand_surface_pts(self, n_pts=100_000, method="bluenoise", seed=None):
        """
        Sample points from the surface of the mesh.

        Args:
            seed (int, optional): Makes the sampling reproducible. Defaults to None, which
                samples differently on every call -- the historical behaviour.
        """
        return rand_sample_pts_mesh(self, n_pts=n_pts, method=method, seed=seed)

    def rand_pts_around_surface(
        self,
        n_pts=100_000,
        surface_method="bluenoise",
        distribution="normal",
        sigma=1.0,
        seed=None,
    ):
        """
        Sample points around the surface of the mesh. For SDF sampling & neural implicit representation models.

        Args:
            seed (int, optional): Makes the sampling reproducible. Defaults to None, which
                samples differently on every call -- the historical behaviour.

        Notes:
            Both draws here are seeded: the base surface points (via `rand_surface_pts`)
            and the offsets applied to them. Seeding only one leaves the result random.
        """
        rng = np.random.default_rng(seed)

        if distribution == "normal":
            rand_gen = rng.multivariate_normal
        elif distribution == "laplace":
            rand_gen = rng.laplace

        base_pts = self.rand_surface_pts(n_pts=n_pts, method=surface_method, seed=seed)
        mean = [0, 0, 0]

        if (distribution == "normal") and (sigma is not None):
            cov = np.identity(len(mean)) * sigma**2
            rand_pts = rand_gen(mean, cov, n_pts)
        elif distribution == "laplace" and (sigma is not None):
            scale = sigma / np.sqrt(2)  # Convert sigma to scale for Laplace
            # size = number of points by the number of dimensions.
            # not needed for multivariate gaussian.
            rand_pts = rand_gen(loc=mean, scale=scale, size=(n_pts, len(mean)))

        samples = base_pts + rand_pts

        return samples

    def get_sdf_pts(self, pts, method="pcu"):
        """
        Calculates the signed distances (SDFs) for a set of points.

        Args:
            pts (np.ndarray): (n_pts, 3) array of points
            method (str, optional): Method to use. Defaults to 'pcu' as its faster

        Returns:
            np.ndarray: (n_pts, ) array of SDFs
        """
        if method == "vtk":
            sdfs = vtk_sdf(pts, self)
        elif method == "pcu":
            # use point-cloud-utils
            # pcu is faster than vtk for large # of points
            # Ensure pts are C-contiguous (default) for the call to pcu_sdf
            # The fix for pcu internal error is in meshTools.py (asfortranarray for vertices)
            sdfs = pcu_sdf(np.ascontiguousarray(pts), self)
        else:
            raise ValueError(f"method {method} not recognized")

        return sdfs

    def get_assd_mesh(self, other_mesh):
        other_mesh = as_mesh(other_mesh, "other_mesh")

        distances1 = np.abs(pcu_sdf(self.point_coords, other_mesh))
        distances2 = np.abs(pcu_sdf(other_mesh.point_coords, self))

        assd = (np.sum(distances1) + np.sum(distances2)) / (len(distances1) + len(distances2))

        return assd

    def get_assd(self, point_cloud):
        if isinstance(point_cloud, Mesh):
            point_cloud = point_cloud.point_coords
        elif isinstance(point_cloud, vtk.vtkPolyData):
            point_cloud = get_mesh_physical_point_coords(point_cloud)
        elif isinstance(point_cloud, np.ndarray):
            pass
        else:
            raise TypeError(
                "point_cloud must be of type Mesh, vtk.vtkPolyData, or np.ndarray, and received: {}".format(
                    type(point_cloud)
                )
            )

        return compute_assd_between_point_clouds(self.point_coords, point_cloud)

    def load_mesh_scalars(self):
        """Back-compat: no-op now that these are computed."""
        return None

    # def add_mesh_scalars(self, scalar_name, scalar_array):
    #     """
    #     Add a scalar array to the mesh.

    #     Parameters
    #     ----------
    #     scalar_name : str
    #         Name of scalar array
    #     scalar_array : numpy.ndarray
    #         Array of scalars to add to mesh.
    #     """
    #     array = numpy_to_vtk(scalar_array)
    #     array.SetName(scalar_name)
    #     self._mesh.GetPointData().AddArray(array)
    #     self.load_mesh_scalars() # Do this because it also updates the number of scalars.

    def set_active_scalars(self, scalar_name):
        """
        Set the active scalar array of the mesh.

        Parameters
        ----------
        scalar_name : str
            Name of scalar array to set as active.
        """
        self.GetPointData().SetActiveScalars(scalar_name)

    def fill_holes(self, max_size=100):
        """
        Fill holes in the mesh.
        """
        filler = vtk.vtkFillHolesFilter()
        filler.SetInputData(self)
        filler.SetHoleSize(max_size)
        filler.Update()

        self.deep_copy(filler.GetOutput())

    def resample_surface(self, subdivisions=2, clusters=10000):
        """
        Resample a surface mesh using the ACVD algorithm:
        Version used:
        - https://github.com/pyvista/pyacvd
        Original version w/ more references:
        - https://github.com/valette/ACVD

        Parameters
        ----------
        subdivisions : int, optional
            Subdivide the mesh to have more points before clustering, by default 2
            Probably not necessary for very dense meshes.
        clusters : int, optional
            The number of clusters (points/vertices) to create during resampling
            surafce, by default 10000
            - This is not exact, might have slight differences.
        """
        mesh_ = resample_surface(self.copy(), subdivisions=subdivisions, clusters=clusters)
        self.deep_copy(mesh_)

    def extract_largest(self):
        """
        Extract the largest connected component of the mesh.
        """
        mesh_ = vtk_extract_largest(self.copy())
        self.deep_copy(mesh_)
        return self

    def orient_surface(self):
        """
        Orient the surface of the mesh.
        """
        mesh_ = orient_surface(self.copy())
        self.deep_copy(mesh_)

    def boolean_operation(
        self,
        other_mesh,
        op="difference",
        clean_inputs=True,
        triangulate_inputs=True,
    ):
        """
        Perform boolean operations using vtkbool library (fast and robust).

        This is a fast alternative to VTK's triangle-based boolean operations
        that avoids memory errors and crashes. Requires vtkbool library.

        Parameters
        ----------
        other_mesh : pyvista.PolyData or Mesh
            The other mesh to combine with
        op : str, optional
            Operation: 'union', 'intersection', 'difference', 'difference2'
            Default is 'difference'
        clean_inputs : bool, optional
            Clean input meshes before operation, by default True
        triangulate_inputs : bool, optional
            Triangulate input meshes before operation, by default True

        Returns
        -------
        Mesh
            Result mesh

        Examples
        --------
        >>> # Subtract another mesh from this one
        >>> result = mesh.boolean_operation(other_mesh, op='difference')
        >>>
        >>> # Union with another mesh
        >>> combined = mesh.boolean_operation(other_mesh, op='union')

        Notes
        -----
        Requires vtkbool: `conda install -c conda-forge vtkbool`
        """

        mesh1 = sanitize_for_boolean(self.copy(), tolerance=1e-5)
        mesh2 = sanitize_for_boolean(other_mesh.copy(), tolerance=1e-5)

        result = boolean_vtkbool(
            mesh1,
            mesh2,
            op=op,
            clean_inputs=clean_inputs,
            triangulate_inputs=triangulate_inputs,
        )

        return Mesh(result)

    def boolean_union(self, other_mesh, **kwargs):
        """
        Compute union with another mesh using vtkbool (fast).

        Convenience wrapper for boolean_operation with op='union'.

        Parameters
        ----------
        other_mesh : pyvista.PolyData or Mesh
            Mesh to union with
        **kwargs : dict
            Additional arguments passed to boolean_operation

        Returns
        -------
        Mesh
            Union of the two meshes

        Notes
        -----
        Requires vtkbool: `conda install -c conda-forge vtkbool`
        """

        return self.boolean_operation(other_mesh, op="union", **kwargs)

    def boolean_difference(self, other_mesh, **kwargs):
        """
        Subtract another mesh from this mesh using vtkbool (fast).

        Convenience wrapper for boolean_operation with op='difference'.

        Parameters
        ----------
        other_mesh : pyvista.PolyData or Mesh
            Mesh to subtract
        **kwargs : dict
            Additional arguments passed to boolean_operation

        Returns
        -------
        Mesh
            Result of this mesh minus other_mesh

        Notes
        -----
        Requires vtkbool: `conda install -c conda-forge vtkbool`
        """
        return self.boolean_operation(other_mesh, op="difference", **kwargs)

    def boolean_intersection(self, other_mesh, **kwargs):
        """
        Compute intersection with another mesh using vtkbool (fast).

        Convenience wrapper for boolean_operation with op='intersection'.

        Parameters
        ----------
        other_mesh : pyvista.PolyData or Mesh
            Mesh to intersect with
        **kwargs : dict
            Additional arguments passed to boolean_operation

        Returns
        -------
        Mesh
            Intersection of the two meshes

        Notes
        -----
        Requires vtkbool: `conda install -c conda-forge vtkbool`
        """
        return self.boolean_operation(other_mesh, op="intersection", **kwargs)

    def apply_transform_to_mesh(self, transform=None, transformer=None, save_transform=True):
        """
        Apply a transformation to the surface mesh.

        Parameters
        ----------
        transform : vtk.vtkTransform, optional
            Transformation to apply to mesh, by default None
        transformer : vtk.vtkTransformFilter, optional
            Can supply transformFilter directly, by default None
        save_transform : bool, optional
            Should transform be saved to list of applied transforms, by default True

        Raises
        ------
        Exception
            No `transform` or `transformer` supplied - have not transformation
            to apply.
        """
        if isinstance(transform, np.ndarray):
            transform = create_transform(transform)
        if (transform is not None) & (transformer is None):
            transformer = vtk.vtkTransformPolyDataFilter()
            transformer.SetTransform(transform)

        elif (transform is None) & (transformer is not None):
            transform = transformer.GetTransform()

        if transformer is not None:
            transformer.SetInputData(self)
            transformer.Update()
            self.deep_copy(transformer.GetOutput())

            if save_transform is True:
                self._list_applied_transforms.append(transform)

        else:
            raise Exception("No transform or transformer provided")

    def reverse_most_recent_transform(self):
        """
        Function to undo the most recent transformation stored in self._list_applied_transforms
        """
        transform = self._list_applied_transforms.pop()
        transform.Inverse()
        self.apply_transform_to_mesh(transform=transform, save_transform=False)

    def reverse_all_transforms(self):
        """
        Function to iterate over all of the self._list_applied_transforms (in reverse order) and undo them.
        """
        while len(self._list_applied_transforms) > 0:
            self.reverse_most_recent_transform()

    def non_rigidly_register(
        self,
        other_mesh,
        as_source=True,
        apply_transform_to_mesh=True,
        return_transformed_mesh=False,
        reg_method="focusr",  # alternatively 'cpd'
        **kwargs,
    ):
        """
        Function to perform non rigid registration between this mesh and another mesh.

        Parameters
        ----------
        other_mesh : pymskt.mesh.Mesh or vtk.vtkPolyData
            Other mesh to use in registration process
        as_source : bool, optional
            Should the current mesh (in this object) be the source or the target, by default True
        apply_transform_to_mesh : bool, optional
            If as_source is True should we apply transformation to internal mesh, by default True
        return_transformed_mesh : bool, optional
            Should we return the registered mesh, by default False

        Returns
        -------
        _type_
            _description_
        """
        # Setup the source & target meshes based on `as_source``
        if as_source is True:
            source = self
            target = other_mesh
        elif as_source is False:
            source = other_mesh
            target = self

        if reg_method == "focusr":
            print("Using focusr for registration")
            # Get registered mesh (source to target)
            source_transformed_to_target = non_rigidly_register(
                target_mesh=target, source_mesh=source, **kwargs
            )
        elif reg_method == "cpd":
            print("Using cpd for registration")
            source_transformed_to_target, reg_params = cpd_register(
                target_mesh=target.copy(), source_mesh=source.copy(), **kwargs
            )

        print("source_transformed_to_target")
        print(source_transformed_to_target)

        # If current mesh is source & apply_transform_to_mesh is true then replace current mesh.
        if (as_source is True) & (apply_transform_to_mesh is True):
            self.deep_copy(source_transformed_to_target)

        # curent mesh is target, or is source & want to return mesh, then return it.
        if (as_source is False) or ((as_source is True) & (return_transformed_mesh is True)):
            return source_transformed_to_target

    def rigidly_register(
        self,
        other_mesh,
        as_source=True,
        apply_transform_to_mesh=True,
        return_transformed_mesh=False,
        return_transform=False,
        max_n_iter=100,
        n_landmarks=1000,
        reg_mode="similarity",
    ):
        """
        Function to perform rigid registration between this mesh and another mesh.

        Parameters
        ----------
        other_mesh : pymskt.mesh.Mesh or vtk.vtkPolyData
            Other mesh to use in registration process
        as_source : bool, optional
            Should the current mesh (in this object) be the source or the target, by default True
        apply_transform_to_mesh : bool, optional
            If as_source is True should we apply transformation to internal mesh, by default True
        return_transformed_mesh : bool, optional
            Should we return the registered mesh, by default False
        max_n_iter : int, optional
            Maximum number of iterations to perform, by default 100
        n_landmarks : int, optional
            Number of landmarks to use in registration, by default 1000
        reg_mode : str, optional
            Mode of registration to use, by default 'similarity' (similarity, rigid, or affine)

        Returns
        -------
        _type_
            _description_
        """

        if (return_transform is True) & (return_transformed_mesh is True):
            raise Exception("Cannot return both transformed mesh and transform")

        # Setup the source & target meshes based on `as_source``
        if as_source is True:
            source = self
            target = other_mesh
        elif as_source is False:
            source = other_mesh
            target = self

        icp_transform = get_icp_transform(
            source=source,
            target=target,
            max_n_iter=max_n_iter,
            n_landmarks=n_landmarks,
            reg_mode=reg_mode,
        )

        # If current mesh is source & apply_transform_to_mesh is true then replace current mesh.
        if (as_source is True) & (apply_transform_to_mesh is True):
            self.apply_transform_to_mesh(transform=icp_transform)

            if return_transformed_mesh is True:
                return self

        # curent mesh is target, or is source & want to return mesh, then return it.
        elif (as_source is False) & (return_transformed_mesh is True):
            return apply_transform(source=source, transform=icp_transform)

        if return_transform is True:
            return icp_transform
        else:
            raise Exception("Nothing to return from rigid registration.")

    def copy_scalars_from_other_mesh_to_current(
        self,
        other_mesh,
        orig_scalars_name=None,  # Default None - therefore will use all scalars from other mesh
        new_scalars_name=None,  # Defaule None - therefore will use the original scalar names
        weighted_avg=True,  # Use weighted average, otherwise guassian smooth transfer
        n_closest=3,
        max_dist=None,
        sigma=1.0,
        idx_coords_to_smooth_base=None,
        idx_coords_to_smooth_other=None,
        set_non_smoothed_scalars_to_zero=True,
        categorical=None,
    ):
        """
        Convenience function to enable easy transfer scalars from another mesh to the current.
        Can use either a gaussian smoothing function, or transfer using nearest neighbours.

        ** This function requires that the `other_mesh` is non-rigidly registered to the surface
            of the mesh inside of this class. Or rigidly registered but using the same anatomy that
            VERY closely matches. Otherwise, the transfered scalars will be bad (really bad!).

        Parameters
        ----------
        other_mesh : pymskt.mesh.Mesh or vtk.vtkPolyData
            Mesh we want to copy
        orig_scalars_name : str or list of str, optional
            Name(s) of the scalar(s) to copy from `other_mesh`, by default None (copy all scalars)
        new_scalars_name : str or list of str, optional
            Name(s) to give to the copied scalar(s), by default None (use original scalar names)
        weighted_avg : bool, optional
            Should we use `weighted average` or `gaussian smooth` methods for transfer, by default True
        n_closest : int, optional
            If `weighted_avg` True, the number of nearest neighbours to use, by default 3
        max_dist : float, optional
            If `weighted_avg` True, the maximum distance to consider when finding nearest neighbours, by default None
        sigma : float, optional
            If `weighted_avg` False, the standard deviation of gaussian kernel, by default 1.
        idx_coords_to_smooth_base : list, optional
            If `weighted_avg` False, list of indices from current mesh to use in transfer, by default None
        idx_coords_to_smooth_other : list, optional
            If `weighted_avg` False, list of indices from `other_mesh` to use in transfer, by default None
        set_non_smoothed_scalars_to_zero : bool, optional
            Should all other indices (not included in idx_coords_to_smooth_other) be set to 0, by default True
        categorical : bool, dict, list, or None, optional
            Specify whether scalars should be treated as categorical. If None (default),
            auto-detects based on data type per array. If bool, applies to all scalars.
            If dict, keys should be scalar names with bool values.
            If list, should have same length as orig_scalars_name with bool values.
        """
        if not isinstance(other_mesh, (vtk.vtkPolyData, Mesh)):
            raise TypeError(
                f"other_mesh must be type `pymskt.mesh.Mesh` or `vtk.vtkPolyData` and received: {type(other_mesh)}"
            )

        if orig_scalars_name is None:
            orig_scalars_name = [
                other_mesh.GetPointData().GetArray(array_idx).GetName()
                for array_idx in range(other_mesh.GetPointData().GetNumberOfArrays())
            ]
        elif isinstance(orig_scalars_name, str):
            orig_scalars_name = [orig_scalars_name]
        if new_scalars_name is None:
            new_scalars_name = orig_scalars_name
        elif isinstance(new_scalars_name, str):
            new_scalars_name = [new_scalars_name]

        array_names = [
            other_mesh.GetPointData().GetArray(array_idx).GetName()
            for array_idx in range(other_mesh.GetPointData().GetNumberOfArrays())
        ]

        if len(orig_scalars_name) != len(new_scalars_name):
            raise ValueError("orig_scalars_name and new_scalars_name must have the same length")

        # Handle categorical parameter for the specific scalars being transferred
        if categorical is None:
            # Auto-detect categorical for each scalar being transferred
            categorical_flags = {}
            for scalar_name in orig_scalars_name:
                if hasattr(other_mesh, "point_data"):
                    arr = other_mesh.point_data[scalar_name]
                else:
                    arr = vtk_to_numpy(other_mesh.GetPointData().GetArray(scalar_name))
                categorical_flags[scalar_name] = np.issubdtype(arr.dtype, np.integer)
        elif isinstance(categorical, bool):
            # Apply same categorical flag to all scalars being transferred
            categorical_flags = {scalar_name: categorical for scalar_name in orig_scalars_name}
        elif isinstance(categorical, (list, tuple)):
            # List of categorical flags, one per scalar
            if len(categorical) != len(orig_scalars_name):
                raise ValueError("categorical list must have same length as orig_scalars_name")
            categorical_flags = {
                scalar_name: cat_flag
                for scalar_name, cat_flag in zip(orig_scalars_name, categorical)
            }
        elif isinstance(categorical, dict):
            # Dictionary of categorical flags
            categorical_flags = categorical.copy()
            # Fill in missing scalars with auto-detection
            for scalar_name in orig_scalars_name:
                if scalar_name not in categorical_flags:
                    if hasattr(other_mesh, "point_data"):
                        arr = other_mesh.point_data[scalar_name]
                    else:
                        arr = vtk_to_numpy(other_mesh.GetPointData().GetArray(scalar_name))
                    categorical_flags[scalar_name] = np.issubdtype(arr.dtype, np.integer)
        else:
            raise ValueError("categorical must be None, bool, list, or dict")

        if weighted_avg is True:
            transferred_scalars = transfer_mesh_scalars_get_weighted_average_n_closest(
                self, other_mesh, n=n_closest, max_dist=max_dist, categorical=categorical_flags
            )
        else:
            raise Exception("Gaussian smoothing only implemented for active scalars")
            transferred_scalars = smooth_scalars_from_second_mesh_onto_base(
                self,
                other_mesh,
                sigma=sigma,
                idx_coords_to_smooth_base=idx_coords_to_smooth_base,
                idx_coords_to_smooth_second=idx_coords_to_smooth_other,
                set_non_smoothed_scalars_to_zero=set_non_smoothed_scalars_to_zero,
            )

        # for array_name in array_names:
        for scalars_idx, scalars_name in enumerate(orig_scalars_name):
            self.point_data[new_scalars_name[scalars_idx]] = transferred_scalars[scalars_name]

        return transferred_scalars

    def calc_distance_to_other_mesh(
        self,
        list_other_meshes=[],
        ray_cast_length=10.0,
        percent_ray_length_opposite_direction=0.25,
        name="thickness (mm)",
        direction=None,
    ):
        """
        Using bone mesh (`_mesh`) and the list of cartilage meshes (`list_cartilage_meshes`)
        calcualte the cartilage thickness for each node on the bone surface.

        Parameters
        ----------
        list_cartilage_labels : list, optional
            Cartilag labels to be used to create cartilage meshes (if they dont
            exist), by default None
        list_cartilage_meshes : list, optional
            Cartilage meshes to be used for calculating cart thickness, by default None
        image_smooth_var_cart : float, optional
            Variance of gaussian filter to be applied to binary cartilage masks,
            by default 0.3125/2
        marching_cubes_threshold : float, optional
            Threshold to create bone surface at, by default 0.5
        ray_cast_length : float, optional
            Length (mm) of ray to cast from bone surface when trying to find cartilage (inner &
            outter shell), by default 10.0
        percent_ray_length_opposite_direction : float, optional
            How far to project ray inside of the bone. This is done just in case the cartilage
            surface ends up slightly inside of (or coincident with) the bone surface, by default 0.25

        Raises
        ------
        Exception
            No cartilage available (either `list_cartilage_meshes` or `list_cartilage_labels`)
        """
        if not isinstance(list_other_meshes, (list, tuple)):
            list_other_meshes = [
                list_other_meshes,
            ]

        # pre-allocate empty thicknesses so that as labels are iterated over, they can all be appended to the same bone.
        distances = np.zeros(self.GetNumberOfPoints())

        # iterate over meshes and add their thicknesses to the thicknesses list.
        for other_mesh in list_other_meshes:
            if direction is None:
                node_data = get_distance_other_surface_at_points(
                    self,
                    other_mesh,
                    ray_cast_length=ray_cast_length,
                    percent_ray_length_opposite_direction=percent_ray_length_opposite_direction,
                )

            elif isinstance(direction, (np.ndarray, list, tuple)):
                direction = np.array(direction)
                norm = np.linalg.norm(direction)
                if norm == 0:
                    raise ValueError(
                        "direction vector must have non-zero magnitude for normalization."
                    )
                direction = direction / norm
                node_data = get_distance_other_surface_at_points_along_unit_vector(
                    self,
                    other_mesh,
                    unit_vector=direction,
                    ray_cast_length=ray_cast_length,
                    percent_ray_length_opposite_direction=percent_ray_length_opposite_direction,
                )
            else:
                raise ValueError(
                    f"direction must be a numpy array, list, or tuple and received: {type(direction)}"
                )

            distances += node_data

        # Assign the thickness scalars to the bone mesh surface.
        distance_scalars = numpy_to_vtk(distances)
        distance_scalars.SetName(name)
        self.GetPointData().AddArray(distance_scalars)
        self.set_active_scalars(name)

    def calc_surface_error(self, other_mesh, new_scalar_name="surface_error"):
        """
        Calculate the surface error between this mesh and another mesh.
        Assign the surface error as a new scalar to this mesh.

        Parameters
        ----------
        other_mesh : pymskt.mesh.Mesh or vtk.vtkPolyData
            Other mesh to calculate surface error with.

        Returns
        -------
        None
        """
        other_mesh = as_mesh(other_mesh, "other_mesh")

        # get sdf for other_pts
        sdf = other_mesh.get_sdf_pts(self.point_coords)

        # add sdf as new scalar to current mesh
        self.set_scalar(new_scalar_name, sdf)

    def transfer_cell_data_to_points(self):
        """
        Transfer the cell data to points data for the mesh.
        """
        cell_data_to_points = vtk.vtkCellDataToPointData()
        cell_data_to_points.SetInputData(self)
        cell_data_to_points.SetPassCellData(False)
        cell_data_to_points.Update()
        self.deep_copy(pv.PolyData(cell_data_to_points.GetOutput()))

    @property
    def seg_image(self):
        """
        Return the `_seg_image` object

        Returns
        -------
        SimpleITK.Image
            Segmentation image used to build the surface mesh
        """
        return self._seg_image

    @seg_image.setter
    def seg_image(self, new_seg_image):
        """
        Set the `_seg_image` of the class to be the inputted `new_seg_image`.

        Parameters
        ----------
        new_seg_image : SimpleITK.Image
            New image to use for creating surface mesh. This can be used to provide image to
            class if it was not provided during `__init__`
        """
        self._seg_image = new_seg_image

    @property
    def mesh(self):
        """
        Return the `_mesh` object

        Returns
        -------
        vtk.vtkPolyData
            The main mesh of this class.
        """
        # print warning that Mesh is now synonymous with pyvista.PolyData and thus
        # this property is redundant and the Mesh object can be used for anything that
        # pyvista.PolyData or vtk.vtkPolyData can be used for.
        print(
            "WARNING: Mesh is now synonymous with pyvista.PolyData and thus this property is redundant and the Mesh object can be used for anything that pyvista.PolyData or vtk.vtkPolyData can be used for."
        )
        return self

    @mesh.setter
    def mesh(self, new_mesh):
        """
        Set the `_mesh` of the class to be the inputted `new_mesh`

        Parameters
        ----------
        new_mesh : vtk.vtkPolyData
            New mesh for this class - or a method to provide a mesh to the class
            after `__init__` has already been run.
        """
        self.deep_copy(new_mesh)

    @property
    def point_coords(self):
        """
        Convenience function to return the vertices (point coordinates) for the surface mesh.

        Returns
        -------
        numpy.ndarray
            Mx3 numpy array containing the x/y/z position of each vertex of the mesh.
        """
        return self.points

    @point_coords.setter
    def point_coords(self, new_point_coords):
        """
        Convenience function to change/update the vertices/points locations

        Parameters
        ----------
        new_point_coords : numpy.ndarray
            n_points X 3 numpy array to replace exisiting point coordinate locations
            This can be used to easily/quickly update the x/y/z position of a set of points on a surface mesh.
            The `new_point_coords` must include the same number of points as the mesh contains.
        """
        self.points = new_point_coords

    # Canonical public API for scalars retrieval
    @property
    def scalar_names(self):
        """
        Convenience function to return the names of the scalars in the mesh

        Returns
        -------
        list
            List of strings containing the names of the scalars in the mesh
        """
        pd = self.GetPointData()
        return [pd.GetArray(i).GetName() for i in range(pd.GetNumberOfArrays())]

    @property
    def n_scalars(self):
        """
        Convenience function to return the number of scalars in the mesh

        Returns
        -------
        int
            Number of scalars in the mesh
        """
        return self.GetPointData().GetNumberOfArrays()

    # Back-compat "private" aliases for scalars (read-only)
    @property
    def _scalar_names(self):
        return self.scalar_names

    @property
    def _n_scalars(self):
        return self.n_scalars

    # @property
    # def scalar(self, scalar_name):
    def get_scalar(self, scalar_name):
        """
        Convenience function to return the array of a scalar in the mesh

        Parameters
        ----------
        scalar_name : str
            Name of the scalar to return

        Returns
        -------
        numpy.ndarray
            Numpy array containing the scalars in the mesh
        """
        return self.point_data[scalar_name]

    # @scalar.setter
    def set_scalar(self, scalar_name, scalar_array):
        """
        Add a scalar array to the mesh.

        Parameters
        ----------
        scalar_name : str
            Name of scalar array
        scalar_array : numpy.ndarray
            Array of scalars to add to mesh.
        """

        self.point_data[scalar_name] = scalar_array

    def remove_scalar(self, scalar_name):
        """
        Remove a scalar array from the mesh.

        Parameters
        ----------
        scalar_name : str
            Name of scalar array
        """
        del self.point_data[scalar_name]

    @property
    def path_seg_image(self):
        """
        Convenience function to get the `path_seg_image`

        Returns
        -------
        str
            Path to the segmentation image
        """
        return self._path_seg_image

    @path_seg_image.setter
    def path_seg_image(self, new_path_seg_image):
        """
        Convenience function to set the `path_seg_image`

        Parameters
        ----------
        new_path_seg_image : str
            String to where segmentation image that should be loaded is.
        """
        self._path_seg_image = new_path_seg_image

    @property
    def label_idx(self):
        """
        Convenience function to get `label_idx`

        Returns
        -------
        int
            Integer indeicating the index/value of the tissues in `seg_image` associated with this mesh.
        """
        return self._label_idx

    @label_idx.setter
    def label_idx(self, new_label_idx):
        """
        Convenience function to set `label_idx`

        Parameters
        ----------
        new_label_idx : int
            Integer indeicating the index/value of the tissues in `seg_image` associated with this mesh.
        """
        self._label_idx = new_label_idx

    @property
    def min_n_pixels(self):
        """
        Convenience function to get the minimum number of pixels for a segmentation region to be created as a mesh.

        Returns
        -------
        int
            Minimum number of pixels needed to create a mesh. Less than this and it will be skipped / error raised.
        """
        return self._min_n_pixels

    @min_n_pixels.setter
    def min_n_pixels(self, new_min_n_pixels):
        """
        Convenience function to set the minimum number of pixels for a segmentation region to be created as a mesh.

        Parameters
        ----------
        new_min_n_pixels : int
            Minimum number of pixels needed to create a mesh. Less than this and it will be skipped / error raised.
        """
        self._min_n_pixels = new_min_n_pixels

    @property
    def list_applied_transforms(self):
        """
        Convenience function to get the list of transformations that have been applied to this mesh.

        Returns
        -------
        list
            List of vtk.vtkTransform objects that have been applied to the current mesh.
        """
        return self._list_applied_transforms

    @list_applied_transforms.setter
    def list_applied_transforms(self, new_list_applied_transforms):
        self._list_applied_transforms = new_list_applied_transforms

    @property
    def edge_lengths(self):
        """
        Convenience function to get the edge lengths of the mesh

        Returns
        -------
        numpy.ndarray
            Numpy array containing the edge lengths of the mesh
        """
        return get_mesh_edge_lengths(self)


class CartilageMesh(Mesh):
    """
    Class to create, store, and process cartilage meshes

    Parameters
    ----------
    mesh : vtk.vtkPolyData, optional
        vtkPolyData object that is basis of surface mesh, by default None
    seg_image : SimpleITK.Image, optional
        Segmentation image that can be used to create surface mesh - used
        instead of mesh, by default None
    path_seg_image : str, optional
        Path to a medical image (.nrrd) to load and create mesh from,
        by default None
    label_idx : int, optional
        Label of anatomy of interest, by default None
    min_n_pixels : int, optional
        All islands smaller than this size are dropped, by default 5000


    Attributes
    ----------
    _mesh : vtk.vtkPolyData
        Item passed from __init__, or created during life of class.
        This is the main surface mesh of this class.
    _seg_image : SimpleITK.Image
        Segmentation image that can be used to create mesh. This is optional.
    path_seg_image : str
        Path to medical image (.nrrd) that can be loaded to create `_seg_image`
        and then creat surface mesh `_mesh`
    label_idx : int
        Integer of anatomy to create surface mesh from `_seg_image`
    min_n_pixels : int
        Minimum number of pixels for an isolated island of a segmentation to be
        retained
    list_applied_transforms : list
        A list of transformations applied to a surface mesh.
        This list allows for undoing of most recent transform, or undoing
        all of them by iterating over the list in reverse.

    Methods
    ----------

    """

    def __init__(
        self, mesh=None, seg_image=None, path_seg_image=None, label_idx=None, min_n_pixels=1000
    ):
        super().__init__(
            mesh=mesh,
            seg_image=seg_image,
            path_seg_image=path_seg_image,
            label_idx=label_idx,
            min_n_pixels=min_n_pixels,
        )

    def copy(self, deep=True):
        """
        Copy the current mesh object.

        Returns
        -------
        CartilageMesh
            A copy of the current mesh object.
        """
        # Get the base Mesh copy first, then convert to CartilageMesh
        mesh_copy = super().copy(deep=deep)
        copy_ = CartilageMesh(mesh_copy)

        return copy_


class BoneMesh(Mesh):
    """
    Class to create, store, and process bone meshes

    Intention is that this class includes functions to process other data & assign it to the bone surface.
    It might be possible that instead this class & a cartilage class or, this class and image data etc. are
    provided to another function or class that does those analyses.

    Parameters
    ----------
    mesh : vtk.vtkPolyData, optional
        vtkPolyData object that is basis of surface mesh, by default None
    seg_image : SimpleITK.Image, optional
        Segmentation image that can be used to create surface mesh - used
        instead of mesh, by default None
    path_seg_image : str, optional
        Path to a medical image (.nrrd) to load and create mesh from,
        by default None
    label_idx : int, optional
        Label of anatomy of interest, by default None
    min_n_pixels : int, optional
        All islands smaller than this size are dropped, by default 5000
    list_cartilage_meshes : list, optional
        List object which contains 1+ `CartilageMesh` objects that wrap
        a vtk.vtkPolyData surface mesh of cartilage, by default None
    list_cartilage_labels : list, optional
        List of `int` values that represent the different cartilage
        regions of interest appropriate for a single bone, by default None
    crop_percent : float, optional
        Proportion value to crop long-axis of bone so it is proportional
        to the width of the bone for standardization purposes, by default 1.0
    bone : str, optional
        String indicating what bone is being analyzed so that cropping
        can be applied appropriatey. {'femur', 'tibia'}, by default 'femur'.
        Patella is not an option because we do not need to crop for the patella.


    Attributes
    ----------
    _mesh : vtk.vtkPolyData
        Item passed from __init__, or created during life of class.
        This is the main surface mesh of this class.
    _seg_image : SimpleITK.Image
        Segmentation image that can be used to create mesh. This is optional.
    path_seg_image : str
        Path to medical image (.nrrd) that can be loaded to create `_seg_image`
        and then creat surface mesh `_mesh`
    label_idx : int
        Integer of anatomy to create surface mesh from `_seg_image`
    min_n_pixels : int
        Minimum number of pixels for an isolated island of a segmentation to be
        retained
    list_applied_transforms : list
        A list of transformations applied to a surface mesh.
        This list allows for undoing of most recent transform, or undoing
        all of them by iterating over the list in reverse.
    crop_percent : float
        Percent of width to crop along long-axis of bone
    bone : str
        A string indicating what bone is being represented by this class.
    list_cartilage_meshes : list
        List of cartialge meshes assigned to this bone.
    list_cartilage_labels : list
        List of cartilage labels for the `_seg_image` that are associated
        with this bone.

    Methods
    ----------

    """

    def __init__(
        self,
        mesh=None,
        seg_image=None,
        path_seg_image=None,
        label_idx=None,
        min_n_pixels=5000,
        list_cartilage_meshes=None,
        list_cartilage_labels=None,
        dict_cartilage_labels=None,
        list_articular_surfaces=None,
        crop_percent=None,
        bone="femur",
        tibia_idx=None,
    ):
        """
        Class initialization

        Parameters
        ----------
        mesh : vtk.vtkPolyData, optional
            vtkPolyData object that is basis of surface mesh, by default None
        seg_image : SimpleITK.Image, optional
            Segmentation image that can be used to create surface mesh - used
            instead of mesh, by default None
        path_seg_image : str, optional
            Path to a medical image (.nrrd) to load and create mesh from,
            by default None
        label_idx : int, optional
            Label of anatomy of interest, by default None
        min_n_pixels : int, optional
            All islands smaller than this size are dropped, by default 5000
        list_cartilage_meshes : list, optional
            List object which contains 1+ `CartilageMesh` objects that wrap
            a vtk.vtkPolyData surface mesh of cartilage, by default None
        list_cartilage_labels : list, optional
            List of `int` values that represent the different cartilage
            regions of interest appropriate for a single bone, by default None
        dict_cartilage_labels : dict, optional
            Dictionary mapping cartilage region names to label values.
            For tibia: {'medial': 2, 'lateral': 3}.
            This enables cleaner API for meniscal analysis without repeatedly
            specifying labels, by default None
        crop_percent : float, optional
            Proportion value to crop long-axis of bone so it is proportional
            to the width of the bone for standardization purposes, by default 1.0
        bone : str, optional
            String indicating what bone is being analyzed so that cropping
            can be applied appropriatey. {'femur', 'tibia'}, by default 'femur'.
            Patella is not an option because we do not need to crop for the patella.
        tibia_idx : int, optional
            Label index for tibia in segmentation (for registrations), by default None
        """
        self._crop_percent = crop_percent
        self._bone = bone
        self._list_cartilage_meshes = list_cartilage_meshes
        self._list_cartilage_labels = list_cartilage_labels
        self._dict_cartilage_labels = dict_cartilage_labels
        self._list_articular_surfaces = list_articular_surfaces
        self._tibia_idx = tibia_idx
        self._meniscus_meshes = {}  # Dictionary to store medial/lateral menisci
        self._meniscal_outcomes = None  # Cache for computed meniscal metrics
        self._meniscal_cart_labels = None  # Cache cartilage labels used for computation

        super().__init__(
            mesh=mesh,
            seg_image=seg_image,
            path_seg_image=path_seg_image,
            label_idx=label_idx,
            min_n_pixels=min_n_pixels,
        )

    def copy(self, deep=True):
        """
        Copy the current mesh object.

        Returns
        -------
        BoneMesh
            A copy of the current mesh object.
        """
        # Get the base Mesh copy first, then convert to BoneMesh
        mesh_copy = super().copy(deep=deep)
        copy_ = BoneMesh(mesh_copy)

        # Copy BoneMesh-specific attributes
        copy_.crop_percent = self.crop_percent
        copy_.bone = self.bone
        copy_.list_cartilage_meshes = (
            self.list_cartilage_meshes.copy()
            if deep and self.list_cartilage_meshes
            else self.list_cartilage_meshes
        )
        copy_.list_cartilage_labels = (
            self.list_cartilage_labels.copy()
            if deep and self.list_cartilage_labels
            else self.list_cartilage_labels
        )
        copy_.dict_cartilage_labels = (
            self.dict_cartilage_labels.copy() if self.dict_cartilage_labels else None
        )
        copy_.list_articular_surfaces = (
            self.list_articular_surfaces.copy()
            if deep and self.list_articular_surfaces
            else self.list_articular_surfaces
        )
        copy_._meniscus_meshes = self._meniscus_meshes.copy()
        copy_._meniscal_outcomes = self._meniscal_outcomes
        copy_._meniscal_cart_labels = self._meniscal_cart_labels

        return copy_

    def create_mesh(
        self,
        smooth_image=True,
        smooth_image_var=0.3125 / 2,
        marching_cubes_threshold=0.5,
        label_idx=None,
        min_n_pixels=None,
        crop_percent=None,
        crop_to_label=True,
    ):
        """
        This is an extension of `Mesh.create_mesh` that enables cropping of bones.
        Bones might need to be cropped (this isnt necessary for cartilage)
        So, adding this functionality to the processing steps before the bone mesh is created.

        All functionality, except for that relevant to `crop_percent` is the same as:
        `Mesh.create_mesh`.

        Create a surface mesh from the classes `_seg_image`. If `_seg_image`
        does not exist, then read it in using `read_seg_image`.

        Parameters
        ----------
        smooth_image : bool, optional
            Should the `_seg_image` be gaussian filtered, by default True
        smooth_image_var : float, optional
            Variance of gaussian filter to apply to `_seg_image`, by default 0.3125/2
        marching_cubes_threshold : float, optional
            Threshold contour level to create surface mesh on, by default 0.5
        label_idx : int, optional
            Label value / index to create mesh from, by default None
        min_n_pixels : int, optional
            Minimum number of continuous pixels to include segmentation island
            in the surface mesh creation, by default None
        crop_percent : [type], optional
            [description], by default None
        crop_to_label : bool, optional
            Smooth and mesh only the bounding box of the label instead of the whole volume,
            by default True. Same mesh; see `Mesh.create_mesh`.

        Raises
        ------
        Exception
            If cropping & bone is not femur or tibia, then raise an error.
        Exception
            If the total number of pixels segmentated (`n_pixels_labelled`) is
            < `min_n_pixels` then there is no object in the image.
        Exception
            If no `_seg_image` and no `label_idx` then we don't know what tissue to create the
            surface mesh from.
        Exception
            If no `_seg_image` or `path_seg_image` then we have no image to create mesh from.
        """

        if self._seg_image is None:
            self.read_seg_image()

        # Bones might need to be cropped (this isnt necessary for cartilage)
        # So, adding this functionality to the processing steps before the bone mesh is created
        if crop_percent is not None:
            self._crop_percent = crop_percent

        if self._crop_percent is not None:
            if "femur" in self._bone:
                bone_crop_distal = True
            elif ("tibia" in self._bone) or ("fibula" in self._bone):
                bone_crop_distal = False
            else:
                raise Exception(
                    'var bone should be "femur",  "tiba", or "fibula" got: {} instead'.format(
                        self._bone
                    )
                )

            self._seg_image = crop_bone_based_on_width(
                self._seg_image,
                self._label_idx,
                percent_width_to_crop_height=self._crop_percent,
                bone_crop_distal=bone_crop_distal,
                idx_crop_on=(
                    self._tibia_idx
                    if ((self._bone == "fibula") and (self._tibia_idx is not None))
                    else None
                ),
            )

        super().create_mesh(
            smooth_image=smooth_image,
            smooth_image_var=smooth_image_var,
            marching_cubes_threshold=marching_cubes_threshold,
            label_idx=label_idx,
            min_n_pixels=min_n_pixels,
            crop_to_label=crop_to_label,
        )

    def create_cartilage_meshes(
        self, image_smooth_var_cart=0.3125 / 2, marching_cubes_threshold=0.5, fix_method="pcu"
    ):
        """
        Helper function to create the list of cartilage meshes from the list of cartilage
        labels.

        Parameters
        ----------
        image_smooth_var_cart : float
            Variance to smooth cartilage segmentations before finding surface using continuous
            marching cubes.
        marching_cubes_threshold : float
            Threshold value to create cartilage surface at from segmentation images.
        fix_method : str or None, optional
            Method passed to ``Mesh.fix_mesh`` after meshing ("pcu" or "meshfix"), by default
            "pcu". ``None`` skips mesh fixing.

        Notes
        -----
        ?? Should this function just be everything inside the for loop and then that
        function gets called somewhere else?
        """

        self._list_cartilage_meshes = []
        # Use property to handle both list_cartilage_labels and dict_cartilage_labels
        for cart_label_idx in self.list_cartilage_labels:
            seg_array_view = sitk.GetArrayViewFromImage(self._seg_image)
            n_pixels_with_cart = np.sum(seg_array_view == cart_label_idx)
            if n_pixels_with_cart == 0:
                warnings.warn(
                    f"Not analyzing cartilage for label {cart_label_idx} because it doesnt have any pixels!",
                    UserWarning,
                )
            else:
                cart_mesh = CartilageMesh(seg_image=self._seg_image, label_idx=cart_label_idx)
                cart_mesh.create_mesh(
                    smooth_image_var=image_smooth_var_cart,
                    marching_cubes_threshold=marching_cubes_threshold,
                )
                if fix_method is not None:
                    cart_mesh.fix_mesh(fix_method)
                self._list_cartilage_meshes.append(cart_mesh)

    def extract_articular_surfaces(self, ray_length=10.0, smooth_iter=100, n_largest=1):
        """
        Extract the articular surface from the cartilage meshes.

        Parameters
        ----------
        ray_length : float, optional
            The length of the ray to cast from each vertex of the cartilage mesh, by default 10.0.
        smooth_iter : int, optional
            The number of iterations to smooth the articular surface, by default 100.
        n_largest : int, optional
            The number of largest regions to get, by default 1.
        """

        self._list_articular_surfaces = extract_articular_surface(
            self, ray_length=ray_length, smooth_iter=smooth_iter, n_largest=n_largest
        )

    def calc_cartilage_thickness(
        self,
        list_cartilage_labels=None,
        list_cartilage_meshes=None,
        image_smooth_var_cart=0.3125 / 2,
        marching_cubes_threshold=0.5,
        ray_cast_length=10.0,
        percent_ray_length_opposite_direction=0.25,
    ):
        """
        Using bone mesh (`_mesh`) and the list of cartilage meshes (`list_cartilage_meshes`)
        calcualte the cartilage thickness for each node on the bone surface.

        Parameters
        ----------
        list_cartilage_labels : list, optional
            Cartilag labels to be used to create cartilage meshes (if they dont
            exist), by default None
        list_cartilage_meshes : list, optional
            Cartilage meshes to be used for calculating cart thickness, by default None
        image_smooth_var_cart : float, optional
            Variance of gaussian filter to be applied to binary cartilage masks,
            by default 0.3125/2
        marching_cubes_threshold : float, optional
            Threshold to create bone surface at, by default 0.5
        ray_cast_length : float, optional
            Length (mm) of ray to cast from bone surface when trying to find cartilage (inner &
            outter shell), by default 10.0
        percent_ray_length_opposite_direction : float, optional
            How far to project ray inside of the bone. This is done just in case the cartilage
            surface ends up slightly inside of (or coincident with) the bone surface, by default 0.25

        Raises
        ------
        Exception
            No cartilage available (either `list_cartilage_meshes` or `list_cartilage_labels`)
        """
        # If new cartilage infor/labels are provided, then replace existing with these ones.
        if list_cartilage_meshes is not None:
            self._list_cartilage_meshes = list_cartilage_meshes
        if list_cartilage_labels is not None:
            self._list_cartilage_labels = list_cartilage_labels

        # If no cartilage stuff provided, then cant do this function - raise exception.
        # Check using property to handle both list_cartilage_labels and dict_cartilage_labels
        if (self._list_cartilage_meshes is None) & (self.list_cartilage_labels is None):
            raise Exception(
                "No cartilage meshes or list of cartilage labels are provided!  - These can be provided either to the class function `calc_cartilage_thickness` directly, or can be specified at the time of instantiating the `BoneMesh` class via list_cartilage_labels or dict_cartilage_labels."
            )

        # if cartilage meshes don't exist yet, then make them.
        if self._list_cartilage_meshes is None:
            self.create_cartilage_meshes(
                image_smooth_var_cart=image_smooth_var_cart,
                marching_cubes_threshold=marching_cubes_threshold,
            )

        # pre-allocate empty thicknesses so that as labels are iterated over, they can all be appended to the same bone.
        thicknesses = np.zeros(self.GetNumberOfPoints())

        # iterate over meshes and add their thicknesses to the thicknesses list.
        for cart_mesh in self._list_cartilage_meshes:
            node_data = get_cartilage_properties_at_points(
                self,
                cart_mesh,
                t2_vtk_image=None,
                #   seg_vtk_image=vtk_seg if assign_seg_label_to_bone is True else None,
                seg_vtk_image=None,
                ray_cast_length=ray_cast_length,
                percent_ray_length_opposite_direction=percent_ray_length_opposite_direction,
            )
            thicknesses += node_data

        # Assign the thickness scalars to the bone mesh surface.
        self.point_data["thickness (mm)"] = thicknesses

    def assign_cartilage_regions(
        self,
        image_smooth_var_cart=0.3125 / 2,
        marching_cubes_threshold=0.5,
        ray_cast_length=10.0,
        percent_ray_length_opposite_direction=0.25,
        n_intersections=2,
    ):
        """
        Assign cartilage regions to the bone surface (e.g. medial/lateral tibial cartilage)
        - Can also be used for femur sub-regions (anterior, medial weight-bearing, etc.)

        Parameters
        ----------
        image_smooth_var_cart : float, optional
            Variance of gaussian filter to be applied to binary cartilage masks,
            by default 0.3125/2
        marching_cubes_threshold : float, optional
            Threshold to create bone surface at, by default 0.5
        ray_cast_length : float, optional
            Length (mm) of ray to cast from bone surface when trying to find cartilage (inner &
            outter shell), by default 10.0
        percent_ray_length_opposite_direction : float, optional
            How far to project ray inside of the bone. This is done just in case the cartilage
            surface ends up slightly inside of (or coincident with) the bone surface, by default 0.25
        n_intersections : int, optional
            Number of intersections to use when ray casting to find cartilage regions, by default 2
            Only use 1 if not using for cartilage and just want to see what object is closest to the bone.
        """
        tmp_filename = "".join(random.choice(string.ascii_lowercase) for i in range(10)) + ".nrrd"
        path_save_tmp_file = os.path.join(tempfile.gettempdir(), tmp_filename)
        # if self._bone == 'femur':
        #     new_seg_image = qc.get_knee_segmentation_with_femur_subregions(seg_image,
        #                                                                    fem_cart_label_idx=1)
        #     sitk.WriteImage(new_seg_image, path_save_tmp_file)
        # else:
        sitk.WriteImage(self._seg_image, path_save_tmp_file)
        vtk_seg_reader = read_nrrd(path_save_tmp_file, set_origin_zero=True)
        vtk_seg = vtk_seg_reader.GetOutput()

        seg_transformer = SitkVtkTransformer(self._seg_image)

        # Delete tmp files
        safely_delete_tmp_file(tempfile.gettempdir(), tmp_filename)

        self.apply_transform_to_mesh(transform=seg_transformer.get_inverse_transform())
        labels = np.zeros(self.GetNumberOfPoints(), dtype=int)

        # if cartilage meshes don't exist yet, then make them.
        if self._list_cartilage_meshes is None:
            self.create_cartilage_meshes(
                image_smooth_var_cart=image_smooth_var_cart,
                marching_cubes_threshold=marching_cubes_threshold,
            )

        # iterate over meshes and add their label (region)
        for cart_mesh in self._list_cartilage_meshes:
            cart_mesh.apply_transform_to_mesh(transform=seg_transformer.get_inverse_transform())
            node_data = get_cartilage_properties_at_points(
                self,
                cart_mesh,
                t2_vtk_image=None,
                seg_vtk_image=vtk_seg,
                ray_cast_length=ray_cast_length,
                percent_ray_length_opposite_direction=percent_ray_length_opposite_direction,
                n_intersections=n_intersections,
            )
            labels += node_data[1]
            cart_mesh.reverse_all_transforms()

        # Assign the label (region) scalars to the bone mesh surface.
        self.point_data["labels"] = labels

        self.reverse_all_transforms()

    def break_cartilage_into_superficial_deep(
        self,
        rel_depth_thresh=0.5,
        resample_cartilage_surface=10_000,
        return_rel_depth=False,
        deep_label=100,
        superficial_label=200,
        sdf_method="vtk",
        cartilage_fix_method="meshfix",
        resample_subdivisions=1,
    ):
        """
        Split the cartilage voxels of this bone into deep / superficial layers.
        See :func:`pymskt.mesh.meshCartilage.break_cartilage_into_superficial_deep`.
        """
        return break_cartilage_into_superficial_deep(
            self,
            rel_depth_thresh=rel_depth_thresh,
            resample_cartilage_surface=resample_cartilage_surface,
            return_rel_depth=return_rel_depth,
            deep_label=deep_label,
            superficial_label=superficial_label,
            sdf_method=sdf_method,
            cartilage_fix_method=cartilage_fix_method,
            resample_subdivisions=resample_subdivisions,
        )

    def get_cart_thickness_mean(self, region_idx):
        """
        Calculate the mean thickness of a given cartilage region.

        Parameters
        ----------
        region_idx : int
            The index of the cartilage region to calculate the mean thickness for.

        Returns
        -------
        float
            The mean thickness of the specified cartilage region.
        """
        region_array = self.get_scalar("labels")
        thickness_array = self.get_scalar("thickness (mm)")

        data = thickness_array[region_array == region_idx]
        if len(data) == 0:
            # print warning
            warnings.warn(f"No data for region {region_idx} - returning mean as nan", UserWarning)
            print(f"Unique labels: {np.unique(region_array)}, region_idx: {region_idx}")
            mean = np.nan
        else:
            # convert to array to avoid runtime errors:
            # RuntimeError: ndarray subclass __array_wrap__ method returned an object which was not an instance of an ndarray subclass
            mean = np.nanmean(np.array(data))

        return mean

    def get_cart_thickness_std(self, region_idx):
        """
        Calculate the standard deviation of the thickness of a given cartilage region.

        Parameters
        ----------
        region_idx : int
            The index of the cartilage region to calculate the standard deviation for.

        Returns
        -------
        float
            The standard deviation of the thickness of the specified cartilage region.
        """
        region_array = self.get_scalar("labels")
        thickness_array = self.get_scalar("thickness (mm)")

        data = thickness_array[region_array == region_idx]
        if len(data) == 0:
            # print warning
            warnings.warn(f"No data for region {region_idx} - returning std as nan", UserWarning)
            print(f"Unique labels: {np.unique(region_array)}, region_idx: {region_idx}")
            std = np.nan
        else:
            # convert to array to avoid runtime errors:
            # RuntimeError: ndarray subclass __array_wrap__ method returned an object which was not an instance of an ndarray subclass
            std = np.nanstd(np.array(data))

        return std

    def get_cart_thickness_percentile(self, region_idx, percentile):
        """
        Calculate the thickness percentile of a given cartilage region.

        Parameters
        ----------
        region_idx : int
            The index of the cartilage region to calculate the thickness percentile for.
        percentile : float
            The percentile to calculate the thickness for. Should be between 0-100.

        Returns
        -------
        float
            The thickness percentile of the specified cartilage region.
        """
        region_array = self.get_scalar("labels")
        thickness_array = self.get_scalar("thickness (mm)")

        if percentile < 1:
            warnings.warn("Percentiles should be between 0-100 and not 0-1", UserWarning)

        data = thickness_array[region_array == region_idx]
        if len(data) == 0:
            # print warning
            warnings.warn(
                f"No data for region {region_idx} - returning percentile as nan", UserWarning
            )
            print(f"Unique labels: {np.unique(region_array)}, region_idx: {region_idx}")
            percentile = np.nan
        else:
            # convert to array to avoid runtime errors:
            # RuntimeError: ndarray subclass __array_wrap__ method returned an object which was not an instance of an ndarray subclass

            percentile = np.percentile(np.array(data), percentile)

        return percentile

    def calc_cartilage_t2(
        self,
        path_t2_nrrd,
        path_seg_to_t2_transform=None,
        ray_cast_length=10.0,
        percent_ray_length_opposite_direction=0.25,
    ):
        """
        Apply cartilage T2 values to bone surface.

        Parameters
        ----------
        path_t2_nrrd : str
            Path to nrrd image of T2 map to load / use.
        path_seg_to_t2_transform : str, optional
            Path to a transform file to be used for aligning T2 map with segmentations,
            by default None
        ray_cast_length : float, optional
            Length (mm) of ray to cast from bone surface when trying to find cartilage (inner &
            outter shell), by default 10.0
        percent_ray_length_opposite_direction : float, optional
            How far to project ray inside of the bone. This is done just in case the cartilage
            surface ends up slightly inside of (or coincident with) the bone surface, by default 0.25
        """
        print("Not yet implemented")
        # if self._list_cartilage_meshes is None:
        #     raise('Should calculate cartialge thickness before getting T2')
        #     # ALTERNATIVELY - COULD ALLOW PASSING OF CARTILAGE REGIONS IN HERE
        #     # THOUGH, DOES THAT JUST COMPLICATE THINGS?

        # if path_seg_transform is not None:
        #     # this is in case there is a transformation needed to align the segmentation with the
        #     # underlying T2 image
        #     seg_transform = sitk.ReadTransform(path_seg_transform)
        #     seg_image = apply_transform_retain_array(self._seg_image,
        #                                              seg_transform,
        #                                              interpolator=sitk.sitkNearestNeighbor)

        #     versor = get_versor_from_transform(seg_transform)
        #     center_transform, rotate_transform, translate_transform = break_versor_into_center_rotate_translate_transforms(versor)
        #     # first apply negative of center of rotation to mesh
        #     self._mesh.apply_transform_to_mesh(transform=center_transform.GetInverse())
        #     # now apply the transform (rotation then translation)
        #     self._mesh.apply_transform_to_mesh(transform=rotate_transform.GetInverse())
        #     self._mesh.apply_transform_to_mesh(transform=translate_transform.GetInverse())
        #     #then undo the center of rotation
        #     self._mesh.apply_transform_to_mesh(transform=center_transform)

        # # Read t2 map (vtk format)
        # vtk_t2map_reader = read_nrrd(path_t2_nrrd,
        #                              set_origin_zero=True)
        # vtk_t2map = vtk_t2map_reader.GetOutput()
        # sitk_t2map = sitk.ReadImage(path_t2_nrrd)
        # t2_transformer = SitkVtkTransformer(sitk_t2map)

        # self._mesh.apply_transform_to_mesh(transform=t2_transformer.get_inverse_transform())

        # t2 = np.zeros(self._mesh.GetNumberOfPoints())
        # # iterate over meshes and add their t2 to the t2 list.
        # for cart_mesh in self._list_cartilage_meshes:
        #     if path_seg_to_t2_transform is not None:
        #         # first apply negative of center of rotation to mesh
        #         cart_mesh.apply_transform_to_mesh(transform=center_transform.GetInverse())
        #         # now apply the transform (rotation then translation)
        #         cart_mesh.apply_transform_to_mesh(transform=rotate_transform.GetInverse())
        #         cart_mesh.apply_transform_to_mesh(transform=translate_transform.GetInverse())
        #         #then undo the center of rotation
        #         cart_mesh.apply_transform_to_mesh(transform=center_transform)

        #     cart_mesh.apply_transform_to_mesh(transform=t2_transformer.get_inverse_transform())
        #     _, t2_data = get_cartilage_properties_at_points(self._mesh,
        #                                                     cart_mesh._mesh,
        #                                                     t2_vtk_image=vtk_t2map,
        #                                                     ray_cast_length=ray_cast_length,
        #                                                     percent_ray_length_opposite_direction=percent_ray_length_opposite_direction
        #                                                     )
        #     t2 += t2_data
        #     cart_mesh.reverse_all_transforms()
        print("NOT DONE!!!")

    def smooth_surface_scalars(
        self,
        smooth_only_cartilage=True,
        scalar_sigma=1.6986436005760381,  # This is a FWHM = 4
        scalar_array_name="thickness (mm)",
        scalar_array_idx=None,
    ):
        """
        Function to smooth the scalars with name `scalar_array_name` on the bone surface.

        Parameters
        ----------
        smooth_only_cartilage : bool, optional
            Should we only smooth where there is cartialge & ignore everywhere else, by default True
        scalar_sigma : float, optional
            Smoothing sigma (standard deviation or sqrt(variance)) for gaussian filter, by default 1.6986436005760381
            default is based on a Full Width Half Maximum (FWHM) of 4mm.
        scalar_array_name : str
            Name of scalar array to smooth, default 'thickness (mm)'.
        scalar_array_idx : int, optional
            Index of the scalar array to smooth (alternative to using `scalar_array_name`) , by default None
        """
        if smooth_only_cartilage is True:
            loc_cartilage = np.where(self.point_data["thickness (mm)"] > 0.01)[0]
        else:
            loc_cartilage = None
        print("loc_cartilage", loc_cartilage)
        mesh_ = gaussian_smooth_surface_scalars(
            self.copy(),
            sigma=scalar_sigma,
            idx_coords_to_smooth=loc_cartilage,
            array_name=scalar_array_name,
            array_idx=scalar_array_idx,
        )

        self.deep_copy(mesh_)

    @property
    def list_cartilage_meshes(self):
        """
        Convenience function to get the list of cartilage meshes

        Returns
        -------
        list
            A list of `CartilageMesh` objects associated with this bone
        """
        return self._list_cartilage_meshes

    @list_cartilage_meshes.setter
    def list_cartilage_meshes(self, new_list_cartilage_meshes):
        """
        Convenience function to set the list of cartilage meshes

        Parameters
        ----------
        new_list_cartilage_meshes : list
            A list of `CartilageMesh` objects associated with this bone
        """
        if isinstance(new_list_cartilage_meshes, list):
            for mesh in new_list_cartilage_meshes:
                if type(mesh) != pymskt.mesh.meshes.CartilageMesh:
                    raise TypeError("Item in `list_cartilage_meshes` is not a `CartilageMesh`")
        elif isinstance(new_list_cartilage_meshes, pymskt.mesh.meshes.CartilageMesh):
            new_list_cartilage_meshes = [
                new_list_cartilage_meshes,
            ]
        self._list_cartilage_meshes = new_list_cartilage_meshes

    @property
    def list_articular_surfaces(self):
        return self._list_articular_surfaces

    @list_articular_surfaces.setter
    def list_articular_surfaces(self, new_list_articular_surfaces):
        """
        Set the articular surfaces: a Mesh / pyvista / vtk polydata, a list of them, or None.
        Every item is stored as a `Mesh`.
        """
        if new_list_articular_surfaces is None:
            self._list_articular_surfaces = None
            return
        if not isinstance(new_list_articular_surfaces, (list, tuple)):
            new_list_articular_surfaces = [new_list_articular_surfaces]
        self._list_articular_surfaces = [
            as_mesh(surface, "Item in `list_articular_surfaces`")
            for surface in new_list_articular_surfaces
        ]

    @property
    def list_cartilage_labels(self):
        """
        Convenience function to get the list of labels for cartilage tissues associated
        with this bone.

        If list_cartilage_labels was not explicitly set but dict_cartilage_labels was,
        this will return the values from dict_cartilage_labels in order.

        Returns
        -------
        list
            list of `int`s for the cartilage tissues associated with this bone.
        """
        # If explicit list provided, use it
        if self._list_cartilage_labels is not None:
            return self._list_cartilage_labels

        # Fall back to values from dict if available
        if self._dict_cartilage_labels is not None:
            return list(self._dict_cartilage_labels.values())

        # Neither provided
        return None

    @list_cartilage_labels.setter
    def list_cartilage_labels(self, new_list_cartilage_labels):
        """
        Convenience function to set the list of labels for cartilage tissues associated
        with this bone

        Parameters
        ----------
        new_list_cartilage_labels : list
            list of `int`s for the cartilage tissues associated with this bone.
        """
        if isinstance(new_list_cartilage_labels, list):
            for label in new_list_cartilage_labels:
                if not isinstance(label, int):
                    raise TypeError(
                        f"Item in `list_cartilage_labels` is not a `int` - got {type(label)}"
                    )
        elif isinstance(new_list_cartilage_labels, int):
            new_list_cartilage_labels = [
                new_list_cartilage_labels,
            ]
        self._list_cartilage_labels = new_list_cartilage_labels

    @property
    def dict_cartilage_labels(self):
        """
        Get the dictionary mapping cartilage region names to label values.

        Returns
        -------
        dict or None
            Dictionary mapping region names (e.g., 'medial', 'lateral') to label values.
            Returns None if not set.
        """
        return self._dict_cartilage_labels

    @dict_cartilage_labels.setter
    def dict_cartilage_labels(self, new_dict_cartilage_labels):
        """
        Set the dictionary mapping cartilage region names to label values.

        Parameters
        ----------
        new_dict_cartilage_labels : dict or None
            Dictionary mapping region names to label values.
            For tibia: {'medial': 2, 'lateral': 3}
        """
        if new_dict_cartilage_labels is not None and not isinstance(
            new_dict_cartilage_labels, dict
        ):
            raise TypeError(
                f"dict_cartilage_labels must be a dict or None, got {type(new_dict_cartilage_labels)}"
            )
        self._dict_cartilage_labels = new_dict_cartilage_labels

    @property
    def crop_percent(self):
        """
        Convenience function to get the value that `crop_percent` is set to.

        Returns
        -------
        float
            Floating point > 0.0 indicating how much of the length of the bone should be included
            when cropping - expressed as a proportion of the width.
        """
        return self._crop_percent

    @crop_percent.setter
    def crop_percent(self, new_crop_percent):
        """
        Convenience function to set the value that `crop_percent` is set to.

        Parameters
        ----------
        new_crop_percent : float
            Floating point > 0.0 indicating how much of the length of the bone should be included
            when cropping - expressed as a proportion of the width.
        """
        if new_crop_percent is None:
            pass

        elif not isinstance(new_crop_percent, float):
            raise TypeError(
                f"New `crop_percent` provided is type {type(new_crop_percent)} - expected `float`"
            )

        self._crop_percent = new_crop_percent

    @property
    def bone(self):
        """
        Convenience function to get the name of the bone in this object.

        Returns
        -------
        str
            Name of the bone in this object - used to help identify how to crop the bone.
        """
        return self._bone

    @bone.setter
    def bone(self, new_bone):
        """
        Convenience function to set the name of the bone in this object.

        Parameters
        ----------
        new_bone : str
            Name of the bone in this object - used to help identify how to crop the bone.
        """
        if not isinstance(new_bone, str):
            raise TypeError(f"New bone provided is type {type(new_bone)} - expected `str`")
        self._bone = new_bone

    # ============================================================================
    # Meniscus Analysis Methods (Tibia-specific)
    # NOTE: Could be refactored into TibiaMesh class inheriting from BoneMesh
    # ============================================================================

    def set_menisci(
        self,
        medial_meniscus=None,
        medial_cart_label=None,
        lateral_meniscus=None,
        lateral_cart_label=None,
        scalar_array_name="labels",
    ):
        """
        Associate meniscus meshes and cartilage labels for meniscal analysis.

        This method stores references to meniscus meshes and their corresponding
        cartilage labels. You can set one or both menisci, but BOTH cartilage labels
        must be provided because tibial axes computation requires both cartilage regions.

        If dict_cartilage_labels was set during initialization, labels can be
        automatically inferred and don't need to be explicitly provided.

        Parameters
        ----------
        medial_meniscus : MeniscusMesh or Mesh, optional
            Medial meniscus mesh, by default None
        medial_cart_label : int or float, optional
            Label value for medial tibial cartilage region. If None, uses value
            from dict_cartilage_labels['medial'] if available.
        lateral_meniscus : MeniscusMesh or Mesh, optional
            Lateral meniscus mesh, by default None
        lateral_cart_label : int or float, optional
            Label value for lateral tibial cartilage region. If None, uses value
            from dict_cartilage_labels['lateral'] if available.
        scalar_array_name : str, optional
            Name of scalar array containing region labels, by default 'labels'

        Raises
        ------
        ValueError
            If no menisci are provided or if cartilage labels cannot be determined

        Examples
        --------
        >>> # With dict_cartilage_labels set at initialization
        >>> tibia = BoneMesh(
        ...     path_seg_image='tibia.nrrd', label_idx=6,
        ...     dict_cartilage_labels={'medial': 2, 'lateral': 3}
        ... )
        >>> tibia.set_menisci(
        ...     medial_meniscus=med_men,
        ...     lateral_meniscus=lat_men
        ... )  # Labels auto-inferred!

        >>> # Or provide labels explicitly (overrides dict_cartilage_labels)
        >>> tibia.set_menisci(
        ...     medial_meniscus=med_men, medial_cart_label=2,
        ...     lateral_meniscus=lat_men, lateral_cart_label=3
        ... )
        """
        # Must provide at least one meniscus
        if medial_meniscus is None and lateral_meniscus is None:
            raise ValueError("At least one meniscus must be provided")

        # Try to get labels from dict_cartilage_labels if not explicitly provided
        if medial_cart_label is None and self._dict_cartilage_labels:
            medial_cart_label = self._dict_cartilage_labels.get("medial")
        if lateral_cart_label is None and self._dict_cartilage_labels:
            lateral_cart_label = self._dict_cartilage_labels.get("lateral")

        # Both cartilage labels are required for axes computation
        if medial_cart_label is None or lateral_cart_label is None:
            raise ValueError(
                "Both medial_cart_label and lateral_cart_label must be provided. "
                "Tibial axes computation requires both cartilage regions, even if only "
                "one meniscus is being analyzed. Either provide them explicitly or set "
                "dict_cartilage_labels={'medial': X, 'lateral': Y} during initialization."
            )

        # Store menisci
        if medial_meniscus is not None:
            self._meniscus_meshes["medial"] = medial_meniscus
        if lateral_meniscus is not None:
            self._meniscus_meshes["lateral"] = lateral_meniscus

        # Store labels (always store both since both are required)
        self._meniscal_cart_labels = {
            "medial": medial_cart_label,
            "lateral": lateral_cart_label,
            "scalar_array_name": scalar_array_name,
        }

        # Clear cached outcomes when menisci/labels are updated
        self._meniscal_outcomes = None

    def compute_meniscal_outcomes(
        self,
        medial_cart_label=None,
        lateral_cart_label=None,
        scalar_array_name=None,
        middle_percentile_range=0.1,
        ray_cast_length=20.0,
        force_recompute=False,
        coverage_area_method="vertex",
    ):
        """
        Compute meniscal extrusion and coverage metrics.

        This method computes extrusion (how far meniscus extends beyond
        cartilage rim) and coverage (percentage of cartilage covered by meniscus)
        for menisci that have been set via set_menisci(). Can compute for one
        or both compartments depending on what was set.

        Parameters
        ----------
        medial_cart_label : int or float, optional
            Label value for medial tibial cartilage region.
            If None, uses label from set_menisci() call.
        lateral_cart_label : int or float, optional
            Label value for lateral tibial cartilage region.
            If None, uses label from set_menisci() call.
        scalar_array_name : str, optional
            Name of scalar array containing region labels.
            If None, uses value from set_menisci() call, by default 'labels'
        middle_percentile_range : float, optional
            Fraction of AP range to use for extrusion measurement, by default 0.1
        ray_cast_length : float, optional
            Length of rays to cast for coverage analysis, by default 20.0 mm
        force_recompute : bool, optional
            Force recomputation even if cached results exist, by default False
        coverage_area_method : {"vertex", "area_weighted"}, optional
            How coverage areas are summed, by default "vertex" (unchanged behaviour).
            "area_weighted" weights each triangle by the fraction of its vertices in the
            region, which removes the low bias of "vertex" on coarse meshes. Its coverage
            keys end in ``_area_weighted``. See ``compute_meniscal_coverage``.

        Returns
        -------
        dict
            Dictionary containing meniscal metrics for available compartments:
            - 'medial_extrusion_mm': medial extrusion distance (mm) [if medial set]
            - 'lateral_extrusion_mm': lateral extrusion distance (mm) [if lateral set]
            - 'medial_coverage_percent': medial coverage percentage [if medial set]
            - 'lateral_coverage_percent': lateral coverage percentage [if lateral set]
            - 'medial_covered_area_mm2': medial covered area (mm²) [if medial set]
            - 'lateral_covered_area_mm2': lateral covered area (mm²) [if lateral set]
            - 'medial_total_area_mm2': total medial cartilage area (mm²) [if medial set]
            - 'lateral_total_area_mm2': total lateral cartilage area (mm²) [if lateral set]
            - 'ml_axis': medial-lateral axis vector
            - 'ap_axis': anterior-posterior axis vector
            - 'is_axis': inferior-superior axis vector

        Raises
        ------
        ValueError
            If no menisci are set or if required labels cannot be determined

        Examples
        --------
        >>> # Set menisci with labels, then compute
        >>> tibia.set_menisci(
        ...     medial_meniscus=med_men, medial_cart_label=2,
        ...     lateral_meniscus=lat_men, lateral_cart_label=3
        ... )
        >>> results = tibia.compute_meniscal_outcomes()
        >>> print(f"Medial extrusion: {results['medial_extrusion_mm']:.2f} mm")

        >>> # Or provide labels explicitly
        >>> results = tibia.compute_meniscal_outcomes(
        ...     medial_cart_label=2, lateral_cart_label=3
        ... )
        """
        # Return cached results if available, computed with the same coverage
        # area method, and not forcing recompute
        cached_method = getattr(self, "_meniscal_coverage_area_method", "vertex")
        if (
            self._meniscal_outcomes is not None
            and not force_recompute
            and cached_method == coverage_area_method
        ):
            return self._meniscal_outcomes

        # Check that at least one meniscus is set
        if not self._meniscus_meshes:
            raise ValueError(
                "No menisci have been set. Use set_menisci() to associate meniscus "
                "meshes and cartilage labels before computing outcomes."
            )

        # Determine which menisci to compute for
        # Get labels (from parameters or cached values)
        # Both labels are ALWAYS required for axes computation
        if medial_cart_label is None:
            if self._meniscal_cart_labels and "medial" in self._meniscal_cart_labels:
                medial_cart_label = self._meniscal_cart_labels["medial"]
            else:
                raise ValueError(
                    "medial_cart_label must be provided either in compute_meniscal_outcomes() "
                    "or previously in set_menisci(). Both cartilage labels are required for "
                    "tibial axes computation, even if only one meniscus is being analyzed."
                )

        if lateral_cart_label is None:
            if self._meniscal_cart_labels and "lateral" in self._meniscal_cart_labels:
                lateral_cart_label = self._meniscal_cart_labels["lateral"]
            else:
                raise ValueError(
                    "lateral_cart_label must be provided either in compute_meniscal_outcomes() "
                    "or previously in set_menisci(). Both cartilage labels are required for "
                    "tibial axes computation, even if only one meniscus is being analyzed."
                )

        # Get scalar array name
        if scalar_array_name is None:
            if self._meniscal_cart_labels and "scalar_array_name" in self._meniscal_cart_labels:
                scalar_array_name = self._meniscal_cart_labels["scalar_array_name"]
            else:
                scalar_array_name = "labels"

        # Import analysis functions
        from pymskt.mesh.mesh_meniscus import analyze_meniscal_metrics

        # Always use the combined analysis function
        # It will handle single meniscus cases by only computing metrics for present menisci
        self._meniscal_outcomes = analyze_meniscal_metrics(
            tibia_mesh=self,
            medial_meniscus_mesh=self._meniscus_meshes.get("medial"),
            lateral_meniscus_mesh=self._meniscus_meshes.get("lateral"),
            medial_cart_label=medial_cart_label,
            lateral_cart_label=lateral_cart_label,
            scalar_array_name=scalar_array_name,
            middle_percentile_range=middle_percentile_range,
            ray_cast_length=ray_cast_length,
            coverage_area_method=coverage_area_method,
        )
        self._meniscal_coverage_area_method = coverage_area_method

        return self._meniscal_outcomes

    @property
    def med_men_extrusion(self):
        """
        Get medial meniscal extrusion value in mm.

        Automatically computes outcomes on first access if not already computed.
        Positive values indicate meniscus extends beyond cartilage rim.

        Returns
        -------
        float
            Medial meniscal extrusion distance in mm

        Raises
        ------
        ValueError
            If menisci haven't been set or if medial meniscus was not included

        Examples
        --------
        >>> tibia.set_menisci(medial_meniscus=med_men, lateral_meniscus=lat_men)
        >>> print(f"Medial extrusion: {tibia.med_men_extrusion:.2f} mm")  # Auto-computes!
        """
        # Auto-compute on first access if not already computed
        if self._meniscal_outcomes is None:
            try:
                self.compute_meniscal_outcomes()
            except Exception as e:
                raise ValueError(
                    f"Cannot compute meniscal outcomes automatically: {str(e)}\n"
                    "Ensure menisci are set via set_menisci() with appropriate labels."
                )

        if "medial_extrusion_mm" not in self._meniscal_outcomes:
            raise ValueError("Medial meniscus was not included in the analysis")
        return self._meniscal_outcomes["medial_extrusion_mm"]

    @property
    def lat_men_extrusion(self):
        """
        Get lateral meniscal extrusion value in mm.

        Automatically computes outcomes on first access if not already computed.
        Positive values indicate meniscus extends beyond cartilage rim.

        Returns
        -------
        float
            Lateral meniscal extrusion distance in mm

        Raises
        ------
        ValueError
            If menisci haven't been set or if lateral meniscus was not included

        Examples
        --------
        >>> tibia.set_menisci(medial_meniscus=med_men, lateral_meniscus=lat_men)
        >>> print(f"Lateral extrusion: {tibia.lat_men_extrusion:.2f} mm")  # Auto-computes!
        """
        # Auto-compute on first access if not already computed
        if self._meniscal_outcomes is None:
            try:
                self.compute_meniscal_outcomes()
            except Exception as e:
                raise ValueError(
                    f"Cannot compute meniscal outcomes automatically: {str(e)}\n"
                    "Ensure menisci are set via set_menisci() with appropriate labels."
                )

        if "lateral_extrusion_mm" not in self._meniscal_outcomes:
            raise ValueError("Lateral meniscus was not included in the analysis")
        return self._meniscal_outcomes["lateral_extrusion_mm"]

    @property
    def med_men_coverage(self):
        """
        Get medial meniscal coverage percentage.

        Automatically computes outcomes on first access if not already computed.

        Returns
        -------
        float
            Percentage of medial cartilage covered by meniscus

        Raises
        ------
        ValueError
            If menisci haven't been set or if medial meniscus was not included

        Examples
        --------
        >>> tibia.set_menisci(medial_meniscus=med_men, lateral_meniscus=lat_men)
        >>> print(f"Medial coverage: {tibia.med_men_coverage:.1f}%")  # Auto-computes!
        """
        # Auto-compute on first access if not already computed
        if self._meniscal_outcomes is None:
            try:
                self.compute_meniscal_outcomes()
            except Exception as e:
                raise ValueError(
                    f"Cannot compute meniscal outcomes automatically: {str(e)}\n"
                    "Ensure menisci are set via set_menisci() with appropriate labels."
                )

        # Outcomes computed with coverage_area_method="area_weighted" store coverage
        # under a suffixed key; return that value when it is the one computed.
        key = "medial_coverage_percent"
        if key not in self._meniscal_outcomes and f"{key}_area_weighted" in self._meniscal_outcomes:
            key = f"{key}_area_weighted"
        if key not in self._meniscal_outcomes:
            raise ValueError("Medial meniscus was not included in the analysis")
        return self._meniscal_outcomes[key]

    @property
    def lat_men_coverage(self):
        """
        Get lateral meniscal coverage percentage.

        Automatically computes outcomes on first access if not already computed.

        Returns
        -------
        float
            Percentage of lateral cartilage covered by meniscus

        Raises
        ------
        ValueError
            If menisci haven't been set or if lateral meniscus was not included

        Examples
        --------
        >>> tibia.set_menisci(medial_meniscus=med_men, lateral_meniscus=lat_men)
        >>> print(f"Lateral coverage: {tibia.lat_men_coverage:.1f}%")  # Auto-computes!
        """
        # Auto-compute on first access if not already computed
        if self._meniscal_outcomes is None:
            try:
                self.compute_meniscal_outcomes()
            except Exception as e:
                raise ValueError(
                    f"Cannot compute meniscal outcomes automatically: {str(e)}\n"
                    "Ensure menisci are set via set_menisci() with appropriate labels."
                )

        # Outcomes computed with coverage_area_method="area_weighted" store coverage
        # under a suffixed key; return that value when it is the one computed.
        key = "lateral_coverage_percent"
        if key not in self._meniscal_outcomes and f"{key}_area_weighted" in self._meniscal_outcomes:
            key = f"{key}_area_weighted"
        if key not in self._meniscal_outcomes:
            raise ValueError("Lateral meniscus was not included in the analysis")
        return self._meniscal_outcomes[key]
