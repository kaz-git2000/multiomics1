##Code Block 1: Import Libraries
import numpy as np
import scipy as sp
import scanpy as sc
import pandas as pd
from IPython.display import display, Markdown
from matplotlib import pyplot as plt
import anndata as ad
import matplotlib.pyplot as plt
import time
import seaborn as sns
from scipy.stats import zscore
from IPython.display import display
import os
import subprocess
from scipy.optimize import nnls
from scipy.spatial.distance import pdist, squareform
import scipy.sparse as sparse
from sklearn.metrics.pairwise import euclidean_distances
from libpysal.weights import KNN
from esda.moran import Moran
from esda.geary import Geary
from scipy.ndimage import gaussian_filter
from sklearn.preprocessing import MinMaxScaler
# pip instal these in command line on local pc. 
####################################################


ms_gene_mappings ={'Hspd1': 'ENSMUSG00000025980', 'Casp8': 'ENSMUSG00000026029', 
                   'Bcl2': 'ENSMUSG00000057329', 'Hspa5': 'ENSMUSG00000026864', 'Casp9': 'ENSMUSG00000028914',
                   'Bax': 'ENSMUSG00000003873', 'Casp3': 'ENSMUSG00000031628', 'Nqo1': 'ENSMUSG00000003849', 
                   'Cyp1a1': 'ENSMUSG00000032315', 'Ddit3': 'ENSMUSG00000025408', 'Xbp1': 'ENSMUSG00000020484', 
                   'Hspa4': 'ENSMUSG00000020361', 'Hsp90aa1': 'ENSMUSG00000021270', 'Atf4': 'ENSMUSG00000042406', 
                   'Hspa1b': 'ENSMUSG00000090877', 'Hspa1a': 'ENSMUSG00000091971', 'Cyp1b1': 'ENSMUSG00000024087', 
                   'Fas': 'ENSMUSG00000024778'}

housekeeping_genes={"HGNC":["Gapdh","Actb","B2m","Hprt","Tbp","Sdha","Pgk1","Ppia","Rplp0"],
    "Ensembl":["ENSMUSG00000057666","ENSMUSG00000029580","ENSMUSG00000060842","ENSMUSG00000044056",
               "ENSMUSG00000072433","ENSMUSG00000018293","ENSMUSG00000030970","ENSMUSG00000018039",
               "ENSMUSG00000067267"]}

mt_mapping_dict1={"Mt-Co1":"ENSMUSG00000064354","Mt-Co2":"ENSMUSG00000064345","Mt-Co3":"ENSMUSG00000064351","Mt-Nd1":"ENSMUSG00000064368","Mt-Nd2":"ENSMUSG00000064367","Mt-Nd3":"ENSMUSG00000065947","Mt-Nd4":"ENSMUSG00000064370","Mt-Nd4l":"ENSMUSG00000064369","Mt-Nd5":"ENSMUSG00000064353","Mt-Nd6":"ENSMUSG00000064352","Mt-Cytb":"ENSMUSG00000064363","Mt-Atp6":"ENSMUSG00000064350","Mt-Atp8":"ENSMUSG00000064349"}


ribo_mapping_dict1={'Rpl7': 'ENSMUSG00000043716', 'Rpl31': 'ENSMUSG00000073702', 'Rpl37a': 'ENSMUSG00000046330', 'Rpl7a': 'ENSMUSG00000062647', 'Rpl12': 'ENSMUSG00000038900', 'Rpl35': 'ENSMUSG00000062997', 'Rps21': 'ENSMUSG00000039001', 'Rpl22l1': 'ENSMUSG00000039221', 'Rps27': 'ENSMUSG00000090733', 'Rpl34': 'ENSMUSG00000062006', 'Rps20': 'ENSMUSG00000028234', 'Rps6': 'ENSMUSG00000028495', 'Rps8': 'ENSMUSG00000047675', 'Rpl11': 'ENSMUSG00000059291', 'Rpl22': 'ENSMUSG00000028936', 'Rpl9': 'ENSMUSG00000047215', 'Rpl5': 'ENSMUSG00000058558', 'Rplp0': 'ENSMUSG00000067274', 'Rpl6': 'ENSMUSG00000029614', 'Rpl21': 'ENSMUSG00000041453', 'Rpl32': 'ENSMUSG00000057841', 'Rps9': 'ENSMUSG00000006333', 'Rpl28': 'ENSMUSG00000030432', 'Rps5': 'ENSMUSG00000012848', 'Rps19': 'ENSMUSG00000040952', 'Rps16': 'ENSMUSG00000037563', 'Rps11': 'ENSMUSG00000003429', 'Rpl13a': 'ENSMUSG00000074129', 'Rpl18': 'ENSMUSG00000059070', 'Rps17': 'ENSMUSG00000061787', 'Rps3': 'ENSMUSG00000030744', 'Rpl27a': 'ENSMUSG00000046364', 'Rps13': 'ENSMUSG00000090862', 'Rps15a': 'ENSMUSG00000008683', 'Rplp2': 'ENSMUSG00000025508', 'Rpl18a': 'ENSMUSG00000045128', 'Rpl13': 'ENSMUSG00000000740', 'Rps25': 'ENSMUSG00000009927', 'Rplp1': 'ENSMUSG00000007892', 'Rpl4': 'ENSMUSG00000032399', 'Rps27l': 'ENSMUSG00000036781', 'Rpl29': 'ENSMUSG00000048758', 'Rpl14': 'ENSMUSG00000025794', 'Rps12': 'ENSMUSG00000061983', 'Rps15': 'ENSMUSG00000063457', 'Rpl41': 'ENSMUSG00000093674', 'Rps26': 'ENSMUSG00000025362', 'Rps27a': 'ENSMUSG00000020460', 'Rpl26': 'ENSMUSG00000060938', 'Rpl23a': 'ENSMUSG00000058546', 'Rpl23': 'ENSMUSG00000071415', 'Rpl19': 'ENSMUSG00000017404', 'Rpl27': 'ENSMUSG00000063316', 'Rpl38': 'ENSMUSG00000057322', 'Rps7': 'ENSMUSG00000061477', 'Rps29': 'ENSMUSG00000034892', 'Rpl36al': 'ENSMUSG00000049751', 'Rps23': 'ENSMUSG00000049517', 'Rpl15': 'ENSMUSG00000012405', 'Rps24': 'ENSMUSG00000025290', 'Rpl37': 'ENSMUSG00000041841', 'Rpl30': 'ENSMUSG00000058600', 'Rpl8': 'ENSMUSG00000003970', 'Rpl3': 'ENSMUSG00000060036', 'Rpl39l': 'ENSMUSG00000039209', 'Rpl35a': 'ENSMUSG00000060636', 'Rpl24': 'ENSMUSG00000098274', 'Rps2': 'ENSMUSG00000044533', 'Rps10': 'ENSMUSG00000052146', 'Rpl10a': 'ENSMUSG00000037805', 'Rps28': 'ENSMUSG00000067288', 'Rps18': 'ENSMUSG00000008668', 'Rpl36': 'ENSMUSG00000057863', 'Rps14': 'ENSMUSG00000024608', 'Rpl17': 'ENSMUSG00000062328', 'Rpl39': 'ENSMUSG00000079641', 'Rpl10': 'ENSMUSG00000008682', 'Rps4x': 'ENSMUSG00000031320', 'Rpl36a': 'ENSMUSG00000079435'}

####################################################

#make Spot-Level Technical Replicability
def spot_tech_replicability(adata):
    try:
        adata.obs['spot_tech_var']=adata.obs[['total_counts','n_genes_by_counts']].var(axis=1)
    except Exception as e:
        print(f"Spot replicability cock-up: {e}")

#make Low-Quality Spot Detection
def spot_noise(adata):
    try:
        adata.obs['spot_noise']=adata.obs['total_counts']/adata.obs['n_genes_by_counts']
    except Exception as e:
        print(f"Spot noise cock-up: {e}")

#make Tissue Edge Effect Score
def tissue_edge_effect(adata):
    try:
        if 'spatial' in adata.obsm.keys():
            adata.obs['tissue_edge_score']=adata.obs.groupby(adata.obsm['spatial'][:,0])['total_counts'].transform(lambda x:x/x.median())
        else:
            print("No spatial coords found ya muppet!")
    except Exception as e:
        print(f"Edge effect cock-up: {e}")

#make Transcript Diffusion Artefact Check
def transcript_diffusion(adata):
    try:
        adata.obs['transcript_diffusion']=adata.obs['total_counts'].rolling(window=5,center=True,min_periods=1).std()
        adata.obs['transcript_diffusion'].fillna(adata.obs['transcript_diffusion'].median(), inplace=True)
    except Exception as e:
        print(f"Diffusion artefact cock-up: {e}")

#make Sequencing Depth vs Spatial Resolution Consistency
def seq_depth_vs_spatial(adata):
    try:
        if 'spatial' in adata.obsm.keys() and adata.obsm['spatial'].shape[0] == adata.shape[0]:
            spatial_coords=pd.DataFrame(adata.obsm['spatial'],columns=['X','Y'],index=adata.obs.index)
            spatial_coords['total_counts']=adata.obs['total_counts']
            spatial_coords['local_mean']=spatial_coords['total_counts'].rolling(window=5,center=True,min_periods=1).mean()
            spatial_coords['local_sd']=spatial_coords['total_counts'].rolling(window=5,center=True,min_periods=1).std()
            spatial_coords['seq_spatial_consistency']=(spatial_coords['total_counts']-spatial_coords['local_mean'])/spatial_coords['local_sd']
            spatial_coords['seq_spatial_consistency'].fillna(0,inplace=True)
            adata.obs['seq_spatial_consistency']=spatial_coords['seq_spatial_consistency']
        else:
            print("No proper spatial coords ya muppet!")
            adata.obs['seq_spatial_consistency']=np.nan
    except Exception as e:
        print(f"Seq depth vs spatial cock-up: {e}")

#make High vs Low-Complexity Spot Check
def spot_complexity(adata):
    try:
        adata.obs['spot_complexity']=adata.obs['n_genes_by_counts']/np.log1p(adata.obs['total_counts'])
    except Exception as e:
        print(f"Spot complexity cock-up: {e}")

#make Compute Spatial Autocorrelation Metrics
def compute_spatial_autocorrelation(adata):
    try:
        if "spatial" not in adata.obsm:
            raise ValueError("No spatial coords found in `adata.obsm['spatial']`.")
        W=KNN.from_array(adata.obsm["spatial"],k=6)
        adata.uns["spatial_moran_i"]=Moran(adata.X.mean(axis=1),W).I
        adata.uns["spatial_geary_c"]=Geary(adata.X.mean(axis=1),W).C
    except Exception as e:
        print(f"Spatial autocorrelation cock-up: {e}")

#make Compute Expression Gradients
#make Fix compute_expression_gradients Func
def compute_expression_gradients(adata):
    try:
        if "spatial" not in adata.obsm:
            raise ValueError("No spatial coords found in `adata.obsm['spatial']`.")
        distances=euclidean_distances(adata.obsm["spatial"])
        expr_data=adata.X.toarray() if sparse.issparse(adata.X) else adata.X
        sorted_idx=np.argsort(distances,axis=1)[:,1:6]
        selected_expr=np.take_along_axis(expr_data,sorted_idx,axis=1)
        mean_gradient=np.mean(np.abs(np.diff(selected_expr,axis=1)),axis=1)
        mean_gradient[mean_gradient<0]=0
        adata.obs["spatial_gradient"]=mean_gradient
    except Exception as e:
        print(f"Expression gradients cock-up: {e}")

#make Compute Housekeeping Variability
def compute_housekeeping_variability(adata):
    try:
        hk_genes=housekeeping_genes["Ensembl"]
        hk_indices=[i for i,gene in enumerate(adata.var_names) if gene in hk_genes]
        if not hk_indices:
            raise ValueError("No housekeeping genes found in `adata.var_names`.")
        hk_expr=adata.X[:,hk_indices].mean(axis=1)
        adata.uns["housekeeping_cv"]=np.std(hk_expr)/np.mean(hk_expr)
    except Exception as e:
        print(f"Housekeeping variability cock-up: {e}")
        
######################################################################################################################
#make Compute Core Metrics - copied over from nb
#make Core metrics computation
def core_metrics(adata):
    try:
        #make Extract raw counts correctly
        raw_counts=adata.X.toarray() if sparse.issparse(adata.X) else adata.X

        #make proof n_genes_by_counts and total_counts exist
        if "total_counts" not in adata.obs:
            adata.obs["total_counts"]=raw_counts.sum(axis=1)
        if "n_genes_by_counts" not in adata.obs:
            adata.obs["n_genes_by_counts"]=np.count_nonzero(raw_counts,axis=1)

        #make Signal-to-Noise Ratio
        mean_signal=raw_counts.mean(axis=1)
        std_noise=raw_counts.std(axis=1)
        snr_vals=mean_signal/(std_noise+1e-10)
        adata.obs['signal_to_noise_ratio']=pd.Series(snr_vals,index=adata.obs.index)

        #make Shannon Entropy
        umi_probs=raw_counts/raw_counts.sum(axis=1,keepdims=True)
        entropy_vals=-np.nansum(umi_probs*np.log2(umi_probs+1e-9),axis=1)
        adata.obs['shannon_entropy']=pd.Series(entropy_vals,index=adata.obs.index)

        #make Gini Coefficient
        gini_vals=[]
        for row in raw_counts:
            sorted_vals=np.sort(row)
            cumvals=np.cumsum(sorted_vals)
            gini=1-(2*np.sum(cumvals))/(len(row)*np.sum(row)+1e-9)+(1/len(row))
            gini_vals.append(gini)
        gini_array=np.array(gini_vals)
        scaled_gini=((gini_array-gini_array.min())/(gini_array.max()-gini_array.min()))*100
        adata.obs['scaled_gini_coefficient']=pd.Series(scaled_gini,index=adata.obs.index)

        #make Housekeeping Stability Index
        hk_genes=['Gapdh','Actb','B2m','Hprt','Tbp','Sdha','Pgk1','Ppia','Rplp0']
        hk_indices=[i for i,gene in enumerate(adata.var_names) if gene in hk_genes]
        if hk_indices:
            hk_expr=raw_counts[:,hk_indices].mean(axis=1)
            hk_stability=100-((hk_expr-hk_expr.mean())/hk_expr.std()*100)
            adata.obs['hk_stability_index_scaled']=pd.Series(hk_stability,index=adata.obs.index)

        #make Complexity Metric
        complexity_vals=adata.obs['n_genes_by_counts']/np.log1p(adata.obs['total_counts'])
        adata.obs['complexity']=pd.Series(complexity_vals,index=adata.obs.index)

        #make proof metrics exist in adata
        missing=[metric for metric in ["signal_to_noise_ratio","shannon_entropy","scaled_gini_coefficient",
                                       "hk_stability_index_scaled","complexity"] if metric not in adata.obs]
        if missing:
            print(f"Core metrics missing: {missing}")

    except Exception as e:
        print(f"Core metrics cock-up: {e}")


######################################################################################################################
#make Fix base_metrics Func - copied over from nb
def base_metrics(adata):
    try:
        #make Extract raw counts
        raw_counts = adata.X.toarray() if sparse.issparse(adata.X) else adata.X
        total_counts = raw_counts.sum(axis=1)

        #make Get mito gene indices
        mito_genes = list(mt_mapping_dict1.values())
        mito_indices = [i for i, g in enumerate(adata.var_names) if g in mito_genes]

        #make Get ribo gene indices
        ribo_genes = list(ribo_mapping_dict1.values())
        ribo_indices = [i for i, g in enumerate(adata.var_names) if g in ribo_genes]

        #make Compute total counts
        adata.obs["redone_total_counts"] = total_counts

        #make Compute n_genes_by_counts
        adata.obs["redone_n_genes_by_counts"] = (raw_counts > 0).sum(axis=1)

        #make Compute mito percentage
        mito_expr = raw_counts[:, mito_indices].sum(axis=1) if mito_indices else np.zeros(raw_counts.shape[0])
        adata.obs["redone_pct_counts_mt"] = (mito_expr / total_counts) * 100

        #make Compute ribo percentage
        ribo_expr = raw_counts[:, ribo_indices].sum(axis=1) if ribo_indices else np.zeros(raw_counts.shape[0])
        adata.obs["redone_pct_counts_ribo"] = (ribo_expr / total_counts) * 100

    except Exception as e:
        print(f"Base metrics cock-up: {e}")

######################################################################################################################
#make Compute Hallmarks & Hemoglobin Metrics - copied over from nb
#make Hallmarks & Hemoglobin metrics computation
def hallmarks(adata):
    try:
        raw_counts=adata.X.toarray() if sparse.issparse(adata.X) else adata.X
        total_counts=raw_counts.sum(axis=1)

        #make Define gene sets for stress metrics using mouse Ensembl IDs
        stress_sets={
            "gini_apoptosis":["Hspd1","Casp8","Bcl2","Casp9","Bax","Casp3"],
            "gini_heat_shock":["Hspa1b","Hspa1a","Hsp90aa1","Hspa5","Hspa4"],
            "gini_enzyme_induced":["Cyp1a1","Cyp1b1","Nqo1"],
            "gini_cell_stress":["Ddit3","Xbp1","Atf4","Hspa5"]
        }

        #make Compute Gini for each gene set
        for metric,genes in stress_sets.items():
            mapped_genes=[ms_gene_mappings.get(g,g) for g in genes]
            indices=[i for i,g in enumerate(adata.var_names) if g in mapped_genes]

            if not indices:
                adata.obs[metric]=0
                continue

            data=raw_counts[:,indices]
            gini_vals=[]
            for row in data:
                sorted_row=np.sort(row)
                cumvals=np.cumsum(sorted_row)
                gini=1-(2*np.sum(cumvals))/(len(row)*np.sum(row)+1e-9)+(1/len(row))
                gini_vals.append(gini)

            adata.obs[metric]=gini_vals

        #make Compute Hemoglobin metrics
        hb_genes=["Hba1","Hba2","Hbb","Hbd","Hbe1","Hbg1","Hbg2","Hbm","Hbq1","Hbz"]
        mapped_hb_genes=[ms_gene_mappings.get(g,g) for g in hb_genes]
        hb_indices=[i for i,g in enumerate(adata.var_names) if g in mapped_hb_genes]

        if hb_indices:
            hb_counts=raw_counts[:,hb_indices].sum(axis=1)
            adata.obs["pct_hemoglobin"]=(hb_counts/total_counts)*100
            min_val,max_val=adata.obs["pct_hemoglobin"].min(),adata.obs["pct_hemoglobin"].max()
            adata.obs["hemoglobin_scaled"]=100*(1-(adata.obs["pct_hemoglobin"]-min_val)/(max_val-min_val)) if max_val>min_val else 100
        else:
            adata.obs["pct_hemoglobin"]=0
            adata.obs["hemoglobin_scaled"]=100

    except Exception as e:
        print(f"Hallmarks computation cock-up: {e}")

######################################################################################################################
#make Fix hk_stability Func - copied over from nb
#make Compute housekeeping stability index for mouse genes
def hk_stability(adata):
    try:
        #make Extract raw counts
        raw_counts = adata.X.toarray() if sparse.issparse(adata.X) else adata.X
        total_counts = raw_counts.sum(axis=1)

        #make Get housekeeping gene indices
        hk_genes = housekeeping_genes["Ensembl"]
        indices = [i for i, g in enumerate(adata.var_names) if g in hk_genes]

        if not indices:
            adata.obs["hk_pct"] = 0
            adata.obs["hk_stability_index_scaled"] = 0
            return

        #make Compute housekeeping gene expression percentage
        hk_expr = raw_counts[:, indices].sum(axis=1)
        adata.obs["hk_pct"] = (hk_expr / total_counts) * 100

        #make Compute control genes with similar expression
        mean_hk_expr = raw_counts[:, indices].mean()
        control_candidates = np.abs(raw_counts.mean(axis=0) - mean_hk_expr).argsort()[:len(indices)]
        control_expr = raw_counts[:, control_candidates].sum(axis=1)
        adata.obs["hk_pct_control"] = (control_expr / total_counts) * 100

        #make Compute random scrambled genes
        available_genes = list(set(range(raw_counts.shape[1])) - set(indices))
        scrambled_genes = np.random.choice(available_genes, len(indices), replace=False)
        scrambled_expr = raw_counts[:, scrambled_genes].sum(axis=1)
        adata.obs["hk_pct_scrambled"] = (scrambled_expr / total_counts) * 100

        #make Compute coefficient of variation (CV%)
        adata.obs["hk_CV%"] = ((adata.obs["hk_pct"] - adata.obs["hk_pct"].mean()) /
                                 adata.obs["hk_pct"].std()) * 100

        #make Compute stability index
        max_CV = adata.obs["hk_CV%"].max()
        adata.obs["hk_stability_index_scaled"] = 100 - (adata.obs["hk_CV%"] / max_CV * 100)

        #make Drop unnecessary column
        adata.obs.drop(columns=["hk_pct_scrambled"], inplace=True)

    except Exception as e:
        print(f"Housekeeping stability cock-up: {e}")

######################################################################################################################


######################################################################################################################

#make Run All QC Metrics
def run_all_qc(adata):
    spot_tech_replicability(adata)
    spot_noise(adata)
    tissue_edge_effect(adata)
    transcript_diffusion(adata)
    seq_depth_vs_spatial(adata)
    spot_complexity(adata)
    compute_spatial_autocorrelation(adata)
    compute_expression_gradients(adata)
    compute_housekeeping_variability(adata)
    core_metrics(adata)
    base_metrics(adata)
    hallmarks(adata)
    hk_stability(adata) 
######################################################################################################################




















