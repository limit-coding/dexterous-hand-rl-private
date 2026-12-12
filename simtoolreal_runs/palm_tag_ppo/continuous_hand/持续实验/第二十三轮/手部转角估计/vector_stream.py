"""Passively sample signed, finger-local force along the actor's same five sensor clocks."""
from common import here,np,torch


class VectorStream:
    def configure(self,sim,layout):
        super().configure(sim,layout)
        if self.args.no_vector:
            return
        self.vector_history=torch.empty((self.depth,layout.size,5,3),device=self.history.device)
        self.vector_frames=[]
        self.vector_ticks=[]
        self.ordered=torch.as_tensor(layout.ravel(),device=self.history.device)

    def sample_touch(self,t,raw):
        result=super().sample_touch(t,raw)
        if self.args.no_vector:
            return result
        # Replicate the physical quantization, retaining direction in the fingertip frame.
        force=self.sim.contact_forces[:,self.sim.pad_indices]
        quat=self.sim.rigid_states[:,self.sim.pad_indices,3:7]
        neg= -quat[:,:,:3]
        cross=2*torch.cross(neg,force,dim=2)
        local=force+quat[:,:,3:4]*cross+torch.cross(neg,cross,dim=2)
        self.vector_history[t%self.depth]=(local*10).round()/10
        if t>=30 and t%5==0:
            ticks=(self.read_ticks[t,self.order][:,None]-self.delays).clamp(min=0)
            vector=self.vector_history[ticks%self.depth,self.lanes,self.fingers]
            self.vector_frames.append(vector[self.ordered].detach().cpu().numpy().copy())
            self.vector_ticks.append(t)
        return result

    def save_vectors(self,result):
        if self.args.no_vector:
            return
        v=np.stack(self.vector_frames)
        x=np.stack(self.frames)
        np.testing.assert_array_equal(self.ticks,self.vector_ticks)
        assert v.shape==x.shape[:2]+(5,3)
        magnitude=np.log1p(np.linalg.norm(v,axis=3).clip(max=20))
        error=np.max(np.abs(magnitude-x[:,:,14:19]))
        assert error<2.e-5 and np.isfinite(v).all()
        dest=here/'run'/(self.args.out+'_vectors.npz')
        tmp=dest.with_suffix('.partial')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,vector=v,ticks=self.ticks,names=self.names,seed=self.args.seed,sha256=self.digest)
        tmp.replace(dest)
        result.update(passive_xyz_frame='each_fingertip_local',vector_magnitude_max_error=float(error))
