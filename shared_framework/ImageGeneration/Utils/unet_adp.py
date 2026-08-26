import torch
import torch.nn as  nn
import torch.nn.functional as F
import numpy as np


class TimeEncoding(nn.Module):
    """ encoding  time with specific fourier code"""
    def __init__(self, embed_dim, scale = 30.):
        super().__init__()
        # calculate w of  sin(2 pi w t)
        self.W = nn.Parameter(torch.randn(embed_dim//2)* scale, requires_grad=False)

    def forward( self, x ):
        x_proj = x[:, None] * self.W[None,  :] * 2 * np.pi
        #  form [sin(2 pi w); cos(2 pi w)]
        return torch.cat( [torch.sin( x_proj ), torch.cos( x_proj )], dim= -1 ) 
    
class Dense(nn.Module):
    """ A fully connected layer that reshapes outputs to feature maps """
    def __init__(self, input_dim, output_dim ):
        super().__init__()
        self.dense = nn.Linear( input_dim, output_dim )

    def forward(self, x):
        # expend two dim for output
        return self.dense( x )[... , None, None]

class ScoreNet(nn.Module):
    """ Initialize a time-dependent scored-base network 
            
    Args:
        marginal_prob_std:  A function that takes time t and gives the standard
                            deviation of the perturbation kernel p_{0t} (x(t)|x(0))
        channels: The number of channels for feature maps of each resolution
        embed_dim:  The dimensionality of Guassion random feature embeddings
    """
    def __init__(self, marginal_prob_std, 
                    channels=[32, 64, 128, 256], 
                    embed_dim = 256):
        super().__init__()
            # Guassian random feature embedding layer for time
        self.embed = nn.Sequential(TimeEncoding(embed_dim= embed_dim), 
                nn.Linear(embed_dim, embed_dim))
            
        
        # U-net Encoder structure with less space and more channels
        self.conv1, self.dense1, self.gnorm1 = self.Conv_Block( 2,  channels[0],   embed_dim,   channels[0], 32, channels[0] ,    conv_stride=1)
        self.conv2, self.dense2, self.gnorm2 = self.Conv_Block( channels[0],    channels[1],   embed_dim,     channels[1], 32, channels[1] )
        self.conv3, self.dense3, self.gnorm3 = self.Conv_Block( channels[1],    channels[2],   embed_dim,     channels[2], 32, channels[2] )
        self.conv4, self.dense4, self.gnorm4 = self.Conv_Block( channels[2],    channels[3],   embed_dim,     channels[3], 32, channels[3] )

        # U-net Decoder structure with more space and less channels
        self.tconv4 = nn.ConvTranspose2d( channels[3], channels[2], 3, stride=2, bias=False )
        self.dense5 = Dense( embed_dim, channels[2] )
        self.tgnorm4 = nn.GroupNorm(32, num_channels=channels[2] )
        self.tconv3 = nn.ConvTranspose2d( channels[2]+channels[2],  channels[1], 3, stride=2, bias=False, output_padding=1 )
        self.dense6 = Dense( embed_dim, channels[1] )
        self.tgnorm3 = nn.GroupNorm(32, num_channels=channels[1] )
        self.tconv2 = nn.ConvTranspose2d( channels[1]+channels[1],  channels[0], 3, stride=2, bias=False, output_padding=1 )
        self.dense7 = Dense( embed_dim, channels[0] )
        self.tgnorm2 = nn.GroupNorm(32, num_channels=channels[0] )

        # The switch activation function 
        self.act = lambda x:  x * torch.sigmoid(x)

        self.tconv1 = nn.ConvTranspose2d(channels[0]+channels[0], 1, 3, stride=1)
        self.marginal_prob_std = marginal_prob_std


    def Conv_Block( self, conv_input_channel, conv_output_channel, 
                    dense_input_dim, dense_output_dim,
                    num_groups, num_channels, conv_stride = 2, ):
        conv = nn.Conv2d( conv_input_channel, conv_output_channel, 3, stride=conv_stride, bias=False )    # to skip connection
        dense = Dense( dense_input_dim, dense_output_dim )
        gnorm = nn.GroupNorm( num_groups, num_channels=num_channels )
        return conv, dense, gnorm

    def AdaptiveAvgPool(self, target_dim, input_dim):
        adaptive_pool = nn.AdaptiveAvgPool2d( target_dim )
        return adaptive_pool( input_dim )
    
    def forward( self, x, t, cond):
        # time encoding
        embed = self.act( self.embed(t) )

        # 保存输入的原始形状用于输出时还原
        original_x_shape = tuple(x[0][0].shape)  
        x = torch.cat( [x, cond], dim=1 )
        h1 = self.AdaptiveAvgPool(target_dim=(512,128), input_dim=x)

        # forward calculating of encoder
        h1 = self.conv1(x)
        h1+= self.dense1(embed)     # inject time
        h1 = self.gnorm1(h1)
        h1 = self.act(h1)
        # print(f' {h1.shape=} ')
        h2 = self.conv2(h1)
        h2+= self.dense2(embed)     # inject time
        h2 = self.gnorm2(h2)
        h2 = self.act(h2)
        # print(f' {h2.shape=} ')
        h3 = self.conv3(h2)
        h3+= self.dense3(embed)     # inject time
        h3 = self.gnorm3(h3)
        h3 = self.act(h3)
        # print(f' {h3.shape=} ')
        h4 = self.conv4(h3)
        h4+= self.dense4(embed)     # inject time
        h4 = self.gnorm4(h4)
        h4 = self.act(h4)

        # forward calculating of decoder
        h = self.tconv4( h4 )
        h += self.dense5( embed )    # inject time 
        h = self.tgnorm4( h )
        h = self.act( h )

        # print(f'1 {h.shape=} ')
        h = self.AdaptiveAvgPool(target_dim=tuple(h3[0][0].shape),  input_dim=h)
        # print(f' AdaptiveAvgPool {h3.shape=} ')
        h = self.tconv3( torch.cat( [h, h3] , dim=1) )
        h+= self.dense6( embed )
        h = self.tgnorm3( h )
        h = self.act( h )
        # print(f' 2{h.shape=} ')
        h = self.AdaptiveAvgPool(target_dim=tuple(h2[0][0].shape),  input_dim=h)
        h = self.tconv2( torch.cat( [h, h2] , dim=1) )
        h+= self.dense7( embed )
        h = self.tgnorm2( h )
        h = self.act(h)
        # print(f' 3{h.shape=} ')
        h = self.AdaptiveAvgPool(target_dim=tuple(h1[0][0].shape),  input_dim=h)
        h = self.tconv1( torch.cat( [h, h1] , dim=1) )
    
        # print(f'{h.shape=} || {h1.shape=} || {h2.shape=}')
        # print(f'--------------------------------------------')
        # ------>  output:  h.shape=torch.Size([4, 1, 28, 28]) || h1.shape=torch.Size([4, 32, 26, 26]) || h2.shape=torch.Size([4, 64, 12, 12])
        # Normalize output [  makes the expected Score's  the second-order norm of  E 
        #           equivalents to the real one  ]
        h = self.AdaptiveAvgPool(target_dim=original_x_shape,  input_dim=h)
        h = h / self.marginal_prob_std( t )[:, None, None, None]
        # print(f' 4{h.shape=} ')

        return h

from copy import deepcopy

class EMA(nn.Module):
    def __init__(self, model, decay=0.9999, device=None):
        super(EMA, self).__init__()
        self.module = deepcopy( model )
        self.module.eval(  )
        self.decay = decay
        self.device = device
        if self.device is  not None:
            self.module.to( device=device )

    def _update( self, model, update_fn ):
        with torch.no_grad(  ):
            for ema_v, model_v in zip( self.module.state_dict().values(), 
                                                                    model.state_dict().values() ):
                if self.device is  not None:
                        model_v = model_v.to( device=self.device )
                ema_v.copy_( update_fn( ema_v, model_v ) )
    
    def update(self, model):
         self._update( model, update_fn=lambda e, m: self.decay * e + ( 1. - self.decay )*m )

    def set( self, model ):
         self._update( model, update_fn=lambda e, m: m )