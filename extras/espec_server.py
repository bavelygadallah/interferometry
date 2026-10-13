# -*- coding: utf-8 -*-

#

# This file is part of the eSpecAnalyzer project

#

#

#

# Distributed under the terms of the GPL license.

# See LICENSE.txt for more info.



"""



An advanced image calculater class that can perform a specific analysis.

In this case it takes three images from the ETTF basler cameras looking at the

electron spectrometer and analyzes them to produce the electron spectrum.

The output can be seen in the form of a 2D resolved spectrum or as a 1D lineout

that is integreated along the divergence of the electron beam.



"""



# PROTECTED REGION ID(eSpecAnalyzer.system_imports) ENABLED START #

# PROTECTED REGION END #    //  eSpecAnalyzer.system_imports



# PyTango imports

import tango

import traceback

from tango import DebugIt

from tango.server import run

from tango.server import Device

from tango.server import attribute, command

from tango.server import device_property

from tango import AttrQuality, DispLevel, DevState

from tango import AttrWriteType, PipeWriteType

from ArchivingDevice import ArchivingDevice

import plotly.express as px

import numpy as np

from scipy.ndimage import gaussian_filter, median_filter

# from eSpecAnalyzerWorker import eSpecAnalyzerWorker

import time

# Additional import

# PROTECTED REGION ID(eSpecAnalyzer.additionnal_import) ENABLED START #

from Archiver import MultiFileArchiver, SingleFileArchiver

from TestingBuffer import ArrayBuffer

# PROTECTED REGION END #    //  eSpecAnalyzer.additionnal_import



__all__ = ["eSpecAnalyzer", "main"]





class eSpecAnalyzer(ArchivingDevice):

    """

    An advanced image calculater class that can perform a specific analysis.

    In this case it takes three images from the ETTF basler cameras looking at the

    electron spectrometer and analyzes them to produce the electron spectrum.

    The output can be seen in the form of a 2D resolved spectrum or as a 1D lineout

    that is integreated along the divergence of the electron beam.



    **Properties:**



    - Device Property

        SubscribeToAttribute1

            - Device Proxy for eSpecVeryLowE camera

            - Type:'DevString'

        SubscribeToAttribute2

            - Device Proxy for eSpecLowE camera

            - Type:'DevString'

        SubscribeToAttribute3

            - Device Proxy for eSpecHighE camera

            - Type:'DevString'

    """

    # PROTECTED REGION ID(eSpecAnalyzer.class_variable) ENABLED START #

    # PROTECTED REGION END #    //  eSpecAnalyzer.class_variable



    # -----------------

    # Device Properties

    # -----------------

    SubscribeToAttribute1 = device_property(

        dtype='str',

        doc="string with name of Tango attribute, e.g. lion/camera/overview-chmb4/Image. mandatory for now. Please make sure the event associated with the data is fired as a data_ready_event and the image is numpy array or bytesarray encoded.\nimage.type should be equal to tango._tango.CmdArgType.DevEncoded for the latter. If type of image is improper, typerror will be raised and no streaming will happen and a ... will appear. If encoded as DevEncoded (bytesarray) type, the bytesarray should be at image.value[1] and not [0], i.e \nthe value is a list with a first value equal to some useful data and second value as the actual image. for example, send [`JPEG-8Bit`, {actual image bytes array}, .... ] from your tango subscribed device. For numpy array, please send plain numpy array.",

        mandatory=True

    )



    SubscribeToAttribute2 = device_property(

        dtype='str',

        doc="string with name of Tango attribute, e.g. lion/camera/overview-chmb4/Image. mandatory for now. Please make sure the event associated with the data is fired as a data_ready_event and the image is numpy array or bytesarray encoded.\nimage.type should be equal to tango._tango.CmdArgType.DevEncoded for the latter. If type of image is improper, typerror will be raised and no streaming will happen and a ... will appear. If encoded as DevEncoded (bytesarray) type, the bytesarray should be at image.value[1] and not [0], i.e \nthe value is a list with a first value equal to some useful data and second value as the actual image. for example, send [`JPEG-8Bit`, {actual image bytes array}, .... ] from your tango subscribed device. For numpy array, please send plain numpy array.",

        mandatory=True

    )



    SubscribeToAttribute3 = device_property(

        dtype='str',

        doc="string with name of Tango attribute, e.g. lion/camera/overview-chmb4/Image. mandatory for now. Please make sure the event associated with the data is fired as a data_ready_event and the image is numpy array or bytesarray encoded.\nimage.type should be equal to tango._tango.CmdArgType.DevEncoded for the latter. If type of image is improper, typerror will be raised and no streaming will happen and a ... will appear. If encoded as DevEncoded (bytesarray) type, the bytesarray should be at image.value[1] and not [0], i.e \nthe value is a list with a first value equal to some useful data and second value as the actual image. for example, send [`JPEG-8Bit`, {actual image bytes array}, .... ] from your tango subscribed device. For numpy array, please send plain numpy array.",

        mandatory=True

    )



    # ----------

    # Attributes

    # ----------



    Waterfall_array = attribute(

        dtype=(('DevFloat',),),

        max_dim_x=6000, max_dim_y=6000,

    )



    Image = attribute(

        dtype=(('DevFloat',),),

        max_dim_x=6000, max_dim_y=6000,

    )



    Spectrum = attribute(

        dtype=('float32',),

        # access=AttrWriteType.READ_WRITE,

        max_dim_x=6000,

    )



    Projection_horizontal = attribute(

        dtype=('float32',),

        # access=AttrWriteType.READ_WRITE,

        max_dim_x=6000,

    )



    E_axis = attribute(

        dtype=('float32',),

        # access=AttrWriteType.READ_WRITE,

        max_dim_x=6000,

    )





    # ---------------

    # General methods

    # ---------------



    def init_device(self):

        """Initializes the attributes and properties of the eSpecAnalyzer."""

        # PROTECTED REGION ID(eSpecAnalyzer.init_device) ENABLED START #

        ArchivingDevice.init_device(self)

        self.set_change_event("ArchivingLastShotNoSaved", True, False)

        

        # FP added

        # TODO: Add a buffer-like class to take care to remove old spectra when adding new ones

        self.data = {'spectra1': ArrayBuffer(),

                     'ShotNo1': [],

                     'spectra2': ArrayBuffer(),

                     'ShotNo2': [],

                     'spectra3': ArrayBuffer(),

                     'ShotNo3': [],

                     'spectra_comb': ArrayBuffer(),

                     "waterfall":None}

        # FP wants to keep

        self.total_shots = 0



        self.Waterfall_array.set_data_ready_event(True)

        self.Image.set_data_ready_event(True)

        self.Spectrum.set_data_ready_event(True)

        self.Projection_horizontal.set_data_ready_event(True)

        self.E_axis.set_data_ready_event(True)



        self.dev_self = tango.DeviceProxy(self.get_name())

        self.t1 = 0

        self.debug_stream("Startup device!")



        # process attribute source

        component_list1 = self.SubscribeToAttribute1.split("/")

        component_list2 = self.SubscribeToAttribute2.split("/")

        component_list3 = self.SubscribeToAttribute3.split("/")

        if len(component_list1)!=4: raise ValueError("Wrong ImageSourceFormat!",self.SubscribeToAttribute1)

        if len(component_list2)!=4: raise ValueError("Wrong ImageSourceFormat!",self.SubscribeToAttribute2)

        if len(component_list3)!=4: raise ValueError("Wrong ImageSourceFormat!",self.SubscribeToAttribute3)

        device_name1 = "{}/{}/{}".format(*component_list1[:-1])

        self._source_attribute_name1 = component_list1[-1]

        device_name2 = "{}/{}/{}".format(*component_list2[:-1])

        self._source_attribute_name2 = component_list2[-1]

        device_name3 = "{}/{}/{}".format(*component_list3[:-1])

        self._source_attribute_name3 = component_list3[-1]

        # subscribe to source

        try:

            self.debug_stream("Start subscribing")

            self._source_device1 = tango.DeviceProxy(device_name1)

            self._source_device1.subscribe_event(

                    self._source_attribute_name1,

                    tango.EventType.DATA_READY_EVENT,

                    self.image_cb1

            )

            self._source_device2 = tango.DeviceProxy(device_name2)

            

            self._source_device2.subscribe_event(

                    self._source_attribute_name2,

                    tango.EventType.DATA_READY_EVENT,

                    self.image_cb2

            )

            self._source_device3 = tango.DeviceProxy(device_name3)

            self._source_device3.subscribe_event(

                    self._source_attribute_name3,

                    tango.EventType.DATA_READY_EVENT,

                    self.image_cb3

            )

            self.debug_stream("Completed subscribing")

        except Exception as ex:

            self.debug_stream("Error while subscribing to source: {}".format(ex))

            self.set_status("Error while subscribing to source: {}".format(ex))

            self.set_state(DevState.FAULT)

            return

        self._date = self._source_device1.ArchivingExperimentPath



        ## Worker class that takes care about the Analysis

        # self._eSpecAnalyzer = eSpecAnalyzerWorker(currDate=self._date)

        ## For testing

        # self.CalcBack()

        # self.RunPipeline()

        self.set_state(DevState.ON)

        self.set_status("Not initialised")

        self.debug_stream("Init completed!")

        # PROTECTED REGION END #    //  eSpecAnalyzer.init_device

        

        return



    @DebugIt()

    def image_cb1(self,evt):

        """

        Gets called when image data_ready_event occurs in the `ImageSource`. 

        After image is received the Pipeline is applied to the new Image. 

        """

        # PROTECTED REGION ID(eSpecAnalyzer.image_cb1) ENABLED START #

        # print('####################################', evt.device.Image)

        

        if evt.err:

            self.debug_stream("image_cb1(): A Image DataReadyEvent error occurred: {}".format(evt.err))

            return

        try:

            # get current image

            img = self._source_device1.read_attribute(self._source_attribute_name1).value

            if isinstance(img, np.ndarray):

                spectrum = img.sum(axis=0)

                # print('added spectrum1: ', spectrum)

                self.data['spectra1'].add(spectrum)

                # print(len(self.data['spectra1']), type(self.data['spectra1']), self.data['spectra1'])

                self.data['ShotNo1'].append(self._source_device1.read_attribute('ArchivingShotNo').value)

                self.debug_stream('image_cb1(): Received Image')

            else:

                raise ValueError("Input Image in wrong format!")

        except Exception as ex:

            self.set_state(DevState.ALARM)

            self.set_status('Error in image_cb1() while setting Image: {}'.format(ex))

            self.error_stream('Error in image_cb1() while setting Image: {}'.format(ex))

            self.error_stream('Trace in image_cb1() while setting Image:' + traceback.format_exc())

            return

        # runs pipeline

        self._run_pipeline()

        # PROTECTED REGION END #    //  eSpecAnalyzer.image_cb1

    @DebugIt()

    def image_cb2(self,evt):

        """

        Gets called when image data_ready_event occurs in the `ImageSource`. 

        After image is received the Pipeline is applied to the new Image. 

        """

        # PROTECTED REGION ID(eSpecAnalyzer.image_cb2) ENABLED START #

        if evt.err:

            self.debug_stream("image_cb2(): A Image DataReadyEvent error occurred: {}".format(evt.err))

            return

        try:

            # get current image

            img = self._source_device2.read_attribute(self._source_attribute_name2).value

            if isinstance(img, np.ndarray):

                self.data['spectra2'].add(img.sum(axis=0))

                self.data['ShotNo2'].append(self._source_device2.read_attribute('ArchivingShotNo').value)

                self.debug_stream('image_cb2(): Received Image')

            else:

                raise ValueError("Input Image in wrong format!")

        except Exception as ex:

            self.set_state(DevState.ALARM)

            self.set_status('Error in image_cb2() while setting Image: {}'.format(ex))

            self.error_stream('Error in image_cb2() while setting Image: {}'.format(ex))

            self.error_stream('Trace in image_cb2() while setting Image:' + traceback.format_exc())

            return

        # runs pipeline

        self._run_pipeline()

        # PROTECTED REGION END #    //  eSpecAnalyzer.image_cb2

    @DebugIt()

    def image_cb3(self,evt):

        """

        Gets called when image data_ready_event occurs in the `ImageSource`. 

        After image is received the Pipeline is applied to the new Image. 

        """

        # PROTECTED REGION ID(eSpecAnalyzer.image_cb3) ENABLED START #

        if evt.err:

            self.debug_stream("image_cb3(): A Image DataReadyEvent error occurred: {}".format(evt.err))

            return

        try:

            # get current image

            img = self._source_device3.read_attribute(self._source_attribute_name3).value

            if isinstance(img, np.ndarray):

                im2 = np.fliplr(img).sum(axis=0)

                self.data['spectra3'].add(im2)#[::-1]

                self.data['ShotNo3'].append(self._source_device3.read_attribute('ArchivingShotNo').value)

                self.debug_stream('image_cb3(): Received Image')

            else:

                raise ValueError("Input Image in wrong format!")

        except Exception as ex:

            self.set_state(DevState.ALARM)

            self.set_status('Error in image_cb3() while setting Image: {}'.format(ex))

            self.error_stream('Error in image_cb3() while setting Image: {}'.format(ex))

            self.error_stream('Trace in image_cb3() while setting Image:' + traceback.format_exc())

            return

        # runs pipeline

        self._run_pipeline()

        # PROTECTED REGION END #    //  eSpecAnalyzer.image_cb3

    @DebugIt()

    def _run_pipeline(self):

        # PROTECTED REGION ID(eSpecAnalyzer._run_pipeline) ENABLED START #

        

        t11 = time.time()

        

        try:

            

            # get current images

            # print(self.data['spectra1'])

            # self.debug_stream(f'_run_pipeline(): The content of spectra1 is: {self.data["spectra1"]}')

            # self.debug_stream(f'_run_pipeline(): The last content of spectra1 is: {self.data["spectra1"][-1]}')

            if isinstance(self.data['spectra1'](-1), np.ndarray):

                self.debug_stream('_run_pipeline(): Confirmed Image1 Present')

            else:

                self.debug_stream('Worker.RunPipeline(): Image1 Not Present')

                return

            

            self.debug_stream(f'_run_pipeline(): The last content of spectra2 is: {self.data["spectra2"](-1)}')

            if isinstance(self.data['spectra2'](-1), np.ndarray):

                self.debug_stream('_run_pipeline(): Confirmed Image2 Present')

            else:

                self.debug_stream('Worker.RunPipeline(): Image2 Not Present')

                return

            

            self.debug_stream(f'_run_pipeline(): The last content of spectra3 is: {self.data["spectra3"](-1)}')

            if isinstance(self.data['spectra3'](-1), np.ndarray):

                self.debug_stream('_run_pipeline(): Confirmed Image3 Present')

            else:

                self.debug_stream('Worker.RunPipeline(): Image3 Not Present')

                return

            

            # print('shot numbers are: ', self.data['ShotNo1'][-1], self.data['ShotNo2'][-1], self.data['ShotNo3'][-1])

            if self.data['ShotNo1'][-1] == self.data['ShotNo2'][-1] == self.data['ShotNo3'][-1]:

                self.debug_stream('_run_pipeline(): Confirmed All images from the same ShotNo ')

            else:

                self.debug_stream('Worker.RunPipeline(): The Images not from the same ShotNo')

                return

            

        except Exception as ex:

            self.set_state(DevState.ALARM)

            self.set_status('Error in _run_pipeline() while Checking Image: {}'.format(ex))

            self.error_stream('Error in _run_pipeline() while Checking Image: {}'.format(ex))

            self.error_stream('Trace in _run_pipeline() while Checking Image:' + traceback.format_exc())

            return

        try:

            self.RunPipeline()

            self.total_shots = self.total_shots + 1

            self.debug_stream('Worker.RunPipeline(): Analysis Completed')

        except Exception as ex:

            self.set_state(DevState.ALARM)

            self.set_status('Error in Worker.RunPipeline() while Analyzing eSpec: {}'.format(ex))

            self.error_stream('Error in Worker.RunPipeline() while Analyzing eSpec: {}'.format(ex))

            self.error_stream('Error in Worker.RunPipeline() while Analyzing eSpec:' + traceback.format_exc())

            

        self.t1 = self.t1+ (time.time()-t11)

        self.debug_stream(f'RunpipeLine time {self.t1} ')

        self.debug_stream(f'Total Shots {self.total_shots}')

        # PROTECTED REGION END #    //  eSpecAnalyzer._run_pipeline



            



        



    def always_executed_hook(self):

        """Method always executed before any TANGO command is executed."""

        # PROTECTED REGION ID(eSpecAnalyzer.always_executed_hook) ENABLED START #

        # PROTECTED REGION END #    //  eSpecAnalyzer.always_executed_hook



    def delete_device(self):

        """Hook to delete resources allocated in init_device.



        This method allows for any memory or other resources allocated in the

        init_device method to be released.  This method is called by the device

        destructor and by the device Init command.

        """

        # PROTECTED REGION ID(eSpecAnalyzer.delete_device) ENABLED START #

        # PROTECTED REGION END #    //  eSpecAnalyzer.delete_device



    # ------------------

    # Attributes methods

    # ------------------

    def read_ProcessedCount(self):

        # PROTECTED REGION ID(eSpecAnalyzer.ProcessedCount_read) ENABLED START #

        """Return the ProcessedCount attribute."""

        return self.waterfall.size

        # PROTECTED REGION END #    //  eSpecAnalyzer.ProcessedCount_read

    def read_Waterfall_array(self):

        # PROTECTED REGION ID(eSpecAnalyzer.Waterfall_array_read) ENABLED START #

        """Return the Waterfall_array attribute."""

        

        sth = self.data['waterfall'].T.astype('float')

        self.debug_stream(f"raw sth: {sth.shape}, {type(sth)}, {sth.dtype}")

        # print('raw sth: ', sth.shape, type(sth), sth.dtype)



        return sth

        # PROTECTED REGION END #    //  eSpecAnalyzer.Waterfall_array_read

    def read_Image(self):

        # PROTECTED REGION ID(eSpecAnalyzer.Image_read) ENABLED START #

        """Return the Image attribute."""

        return self.data['waterfall'].T

        # PROTECTED REGION END #    //  eSpecAnalyzer.Image_read

    def read_Spectrum(self):

        # PROTECTED REGION ID(eSpecAnalyzer.Spectrum_read) ENABLED START #

        """Return the Spectrum attribute."""

        if len(self.data['spectra_comb'])!=0:

            return self.data['spectra_comb'](-1)

        return None

        # PROTECTED REGION END #    //  eSpecAnalyzer.Spectrum_read

    def read_Projection_horizontal(self):

        # PROTECTED REGION ID(eSpecAnalyzer.Projection_horizontal_read) ENABLED START #

        """Return the Projection_horizontal attribute."""

        if len(self.data['spectra_comb'])!=0:

            return self.data['spectra_comb'](-1)

        return None

        # PROTECTED REGION END #    //  eSpecAnalyzer.Projection_horizontal_read

    def read_E_axis(self):

        # PROTECTED REGION ID(eSpecAnalyzer.E_axis_read) ENABLED START #

        """Return the E_axis attribute."""

        return np.linspace(10, 2000, 5760)  # [eV]

        # PROTECTED REGION END #    //  eSpecAnalyzer.E_axis_read

        

    # --------

    # Commands

    # --------



    @command(

    )

    @DebugIt()

    def RunPipeline(self):

        # PROTECTED REGION ID(eSpecAnalyzer.RunPipeline) ENABLED START #

        """

        :rtype: PyTango.DevVoid

        """

        # pass

        

        self.set_state(DevState.RUNNING)

        self.debug_stream("Start Pipeline!")

        

        print('Working with shot numbers: ',

              self.data['ShotNo1'][-1],

              self.data['ShotNo2'][-1],

              self.data['ShotNo3'][-1])

        # self.debug_stream

        # self.info_stream

        # self.error_stream



        try:

            spectra = [self.data['spectra1'](-1),

                       self.data['spectra2'](-1),

                       self.data['spectra3'](-1)]

            # as all spectra might have different length in values, flatten

            # this into one spectrum with list comprehension

            # https://stackoverflow.com/questions/952914/how-do-i-make-a-flat-list-out-of-a-list-of-lists

            flat_list = [x for xs in spectra for x in xs]

            

            # save the combined spectra for reference

            self.debug_stream(f"self.data['spectra_comb'].shape: {self.data['spectra_comb'].shape}")

            self.debug_stream(f"np.array(flat_list).shape: {np.array(flat_list).shape}")

            self.data['spectra_comb'].add(np.array(flat_list))

            

            # save the waterfall

            self.data['waterfall'] = np.flipud(self.data['spectra_comb'].array)

            self.debug_stream(f"Waterfall image shape: {self.data['waterfall'].shape}")

            self.debug_stream('Worker.RunPipeline(): Analysis Completed')

            self.debug_stream('Pushing Spectrum data_ready event')

            self.dev_self = tango.DeviceProxy(self.get_name())

            

            # need to rename this to something else, e.g. the waterfall

            # self.push_data_ready_event('Spectrum', self._eSpecAnalyzer._ShotNo1)

            self.push_data_ready_event('Image', self.data['ShotNo2'][-1])

            self.push_data_ready_event('Spectrum', self.data['ShotNo2'][-1])

            

            self.debug_stream('Data Pushed')

        except Exception as ex:

            self.set_state(DevState.ALARM)

            self.set_status('Error in Worker.RunPipeline() while Analyzing eSpec: {}'.format(ex))

            self.error_stream('Error in Worker.RunPipeline() while Analyzing eSpec: {}'.format(ex))

            self.error_stream('Error in Worker.RunPipeline() while Analyzing eSpec:' + traceback.format_exc())



        self.debug_stream("Finished Pipeline!")

        self.set_state(DevState.ON)

        # PROTECTED REGION END #    //  eSpecAnalyzer.RunPipeline



    @command(

    )

    @DebugIt()

    def CalcBack(self):

        # PROTECTED REGION ID(eSpecAnalyzer.CalcBack) ENABLED START #

        """

        :rtype: PyTango.DevVoid

        """

        pass

        # PROTECTED REGION END #    //  eSpecAnalyzer.CalcBack



    @command(

    )

    @DebugIt()

    def ResetStatus(self):

        # PROTECTED REGION ID(eSpecAnalyzer.ResetStatus) ENABLED START #

        """

        :rtype: PyTango.DevVoid

        """

        pass

        # PROTECTED REGION END #    //  eSpecAnalyzer.ResetStatus



    @command(

    )

    @DebugIt()

    def SaveLastPlot(self):

        # PROTECTED REGION ID(eSpecAnalyzer.SaveLastPlot) ENABLED START #

        """

        :rtype: PyTango.DevVoid

        """

        pass

        # PROTECTED REGION END #    //  eSpecAnalyzer.SaveLastPlot



# ----------

# Run server

# ----------



# PROTECTED REGION ID(eSpecAnalyzer.custom_code) ENABLED START #

# PROTECTED REGION END #    //  eSpecAnalyzer.custom_code





def main(args=None, **kwargs):

    """Main function of the eSpecAnalyzer module."""

    # PROTECTED REGION ID(eSpecAnalyzer.main) ENABLED START #

    return run((eSpecAnalyzer,), args=args, **kwargs)

    # PROTECTED REGION END #    //  eSpecAnalyzer.main



# PROTECTED REGION ID(eSpecAnalyzer.custom_functions) ENABLED START #

# PROTECTED REGION END #    //  eSpecAnalyzer.custom_functions





if __name__ == '__main__':

    main() 