/* Web Worker entry: physics + policy off the main thread.  All scripts are this site's own files. */
importScripts('vendor/mujoco_classic.js', 'relimb_core.js', 'sim_host.js');
self.ReLimbHost.bindWorker(self);
