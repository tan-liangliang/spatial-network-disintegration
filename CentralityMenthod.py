import networkx as nx
import openpyxl as xl
import numpy as np
import copy
import matplotlib.pyplot as plt
import random


def DegreeCentrality(net, grid, pos):
    """
     net:输入网络  pos：节点位置坐标  grid：网格坐标
    """
    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())  # 网格索引
    grid_pos = list(grid.values())  # 网格四个点坐标

    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += net.degree(j)

    return cen_node, weight



def AverageDegree(net, grid, pos):

    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())  # 网格索引
    grid_pos = list(grid.values())  # 网格四个点坐标
    cen_dict = nx.average_neighbor_degree(net)

    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += cen_dict[j]

    return cen_node, weight



def BetweennessCentrality(net, grid, pos):

    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())  # 网格索引
    grid_pos = list(grid.values())  # 网格四个点坐标
    cen_dict = nx.betweenness_centrality(net)

    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += cen_dict[j]

    return cen_node, weight


#
# def K_CoreCentrality(net, grid, pos):  # 原来是CC
#
#     node_list = nx.nodes(net)
#     cen_node, weight = {}, {}
#     grid_index = list(grid.keys())  # 网格索引
#     grid_pos = list(grid.values())  # 网格四个点坐标
#     cen_dict = nx.k_core(net,k=2)
#
#     for i in grid_index:
#         weight[i] = 0
#         cen_node[i] = []
#         for j in node_list:
#             if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
#                     grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
#                 cen_node[i].append(j)
#                 weight[i] += cen_dict[j]
#
#     return cen_node, weight



def EigenvectorCentrality(net, grid, pos):

    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())  # 网格索引
    grid_pos = list(grid.values())  # 网格四个点坐标
    cen_dict = nx.eigenvector_centrality(net, tol=1.0e-3)

    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += cen_dict[j]

    return cen_node, weight



def SubgraphCentrality(net, grid, pos):

    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())  # 网格索引
    grid_pos = list(grid.values())  # 网格四个点坐标
    cen_dict = nx.subgraph_centrality(net)

    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += cen_dict[j]

    return cen_node, weight



def PageRankCentrality(net, grid, pos):

    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())  # 网格索引
    grid_pos = list(grid.values())  # 网格四个点坐标
    cen_dict = nx.pagerank(net)

    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += cen_dict[j]

    return cen_node, weight



def ClusteringCoefficient(net, grid, pos):

    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())  # 网格索引
    grid_pos = list(grid.values())  # 网格四个点坐标
    cen_dict = nx.clustering(net)

    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += cen_dict[j]

    return cen_node, weight



def Counts_High_Order_Nodes(net, depth = 2):
    NODES_LIST = list(net.nodes)
    output = {}
    output = output.fromkeys(NODES_LIST)
    for node in NODES_LIST:
        layers = dict(nx.bfs_successors(net, source=node, depth_limit=depth))
        high_order_nodes = sum([len(i) for i in layers.values()])
        output[node] = high_order_nodes

    return output
def HighOrderNumNodes(net, grid, pos):

    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())  # 网格索引
    grid_pos = list(grid.values())  # 网格四个点坐标
    cen_dict = Counts_High_Order_Nodes(net, depth=2)

    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += cen_dict[j]

    return cen_node, weight



def Calculate_CI(net, l=2):
    ci_dict = {}
    for i in net.nodes():
        ki = net.degree(i)
        ball_nodes = nx.single_source_shortest_path_length(net, i, cutoff=l)
        boundary_nodes = [node for node, dist in ball_nodes.items() if dist == l]
        ci = (ki - 1) * sum((net.degree(j) - 1) for j in boundary_nodes)
        ci_dict[i] = ci
    return ci_dict
def CollectiveInfluence(net, grid, pos):

    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())  # 网格索引
    grid_pos = list(grid.values())  # 网格四个点坐标
    cen_dict = Calculate_CI(net, l=2)

    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += cen_dict[j]

    return cen_node, weight


epsilon = 1e-9  # 定义一个小的epsilon值

# 比较两个浮点数是否在epsilon范围内相等
def is_close(a, b, epsilon):
    return abs(a - b) < epsilon

def Numedge(net, Grid, pos):
    edge_list = list(net.edges)
    cen_edge, weight = {}, {}
    grid_index = list(Grid.keys())
    # print("网格索引：", grid_index)
    grid_pos = list(Grid.values())
    # print("网格四个点坐标：", grid_pos)
    for i in grid_index:
        weight[i] = 0
        cen_edge[i] = []
        for edge in edge_list:
            cor = [pos[edge[0]], pos[edge[1]]]  # 判断至少有一个端点在方格内
            if (grid_pos[i][0][0] <= cor[0][0] <= grid_pos[i][1][0] and grid_pos[i][0][1] <= cor[0][1] <=
                grid_pos[i][2][1]) or \
                    (grid_pos[i][0][0] <= cor[1][0] <= grid_pos[i][1][0] and grid_pos[i][0][1] <= cor[1][1] <=
                     grid_pos[i][2][1]):
                cen_edge[i].append(edge)
                weight[i] += 1
            else:  # 两个端点都不在方格内
                if cor[0][0] - cor[1][0] == 0:  # 平行y轴

                    if grid_pos[i][0][0] <= cor[0][0] <= grid_pos[i][1][0]:
                        # 检查网格单元格的y坐标是否在线段的y坐标范围内
                        miny = min(cor[0][1], cor[1][1])
                        maxy = max(cor[0][1], cor[1][1])
                        if miny <= grid_pos[i][0][1] and maxy >= grid_pos[i][2][1]:
                            cen_edge[i].append(edge)
                            weight[i] += 1



                elif cor[0][1] - cor[1][1] == 0:  # 平行x轴

                    if grid_pos[i][0][1] <= cor[0][1] <= grid_pos[i][2][1]:
                        # 检查网格单元格的y坐标是否在线段的y坐标范围内
                        minx = min(cor[0][0], cor[1][0])
                        maxx = max(cor[0][0], cor[1][0])
                        if minx <= grid_pos[i][0][0] and maxx >= grid_pos[i][1][0]:
                            cen_edge[i].append(edge)
                            weight[i] += 1

                else:

                    slope = (cor[1][1] - cor[0][1]) / (cor[1][0] - cor[0][0])  # 斜率
                    intercept = cor[0][1] - slope * cor[0][0]  # 截距
                    # print(slope)
                    # print(intercept)

                    ver_x1 = grid_pos[i][0][0]
                    ver_y1 = slope * ver_x1 + intercept

                    ver_x2 = grid_pos[i][1][0]
                    ver_y2 = slope * ver_x2 + intercept

                    ver_y3 = grid_pos[i][0][1]
                    ver_x3 = (ver_y3 - intercept) / slope

                    ver_y4 = grid_pos[i][2][1]
                    ver_x4 = (ver_y4 - intercept) / slope

                    min_x_cor = min(cor[0][0], cor[1][0])
                    max_x_cor = max(cor[0][0], cor[1][0])
                    min_y_cor = min(cor[0][1], cor[1][1])
                    max_y_cor = max(cor[0][1], cor[1][1])

                    min_x_squa = min(grid_pos[i][0][0], grid_pos[i][1][0])
                    max_x_squa = max(grid_pos[i][0][0], grid_pos[i][1][0])
                    min_y_squa = min(grid_pos[i][0][1], grid_pos[i][2][1])
                    max_y_squa = max(grid_pos[i][0][1], grid_pos[i][2][1])

                    # 使用 is_close 函数来比较浮点数
                    points = [(ver_x1, ver_y1), (ver_x2, ver_y2), (ver_x3, ver_y3), (ver_x4, ver_y4)]
                    for point in points:
                        if is_close(point[0], min_x_cor, epsilon) or is_close(point[0], max_x_cor, epsilon) or (
                                min_x_cor < point[0] < max_x_cor):
                            if is_close(point[1], min_y_cor, epsilon) or is_close(point[1], max_y_cor, epsilon) or (
                                    min_y_cor < point[1] < max_y_cor):
                                if is_close(point[0], min_x_squa, epsilon) or is_close(point[0], max_x_squa,
                                                                                       epsilon) or (
                                        min_x_squa < point[0] < max_x_squa):
                                    if is_close(point[1], min_y_squa, epsilon) or is_close(point[1], max_y_squa,
                                                                                           epsilon) or (
                                            min_y_squa < point[1] < max_y_squa):
                                        cen_edge[i].append(edge)
                                        weight[i] += 1
                                        break

    return cen_edge, weight




def EdgeBetweenness(net, grid, pos):
    edge_list = list(net.edges)
    cen_edge, weight = {}, {}
    grid_index = list(grid.keys())
    # print("网格索引：", grid_index)
    grid_pos = list(grid.values())
    # print("网格四个点坐标：", grid_pos)
    edge_dict = nx.edge_betweenness_centrality(net)
    for i in grid_index:
        weight[i] = 0
        cen_edge[i] = []
        for edge in edge_list:
            cor = [pos[edge[0]], pos[edge[1]]]
            if (grid_pos[i][0][0] <= cor[0][0] <= grid_pos[i][1][0] and grid_pos[i][0][1] <= cor[0][1] <= grid_pos[i][2][1]) or \
               (grid_pos[i][0][0] <= cor[1][0] <= grid_pos[i][1][0] and grid_pos[i][0][1] <= cor[1][1] <= grid_pos[i][2][1]):
                cen_edge[i].append(edge)
                weight[i] += edge_dict[edge]
            else:
                if cor[0][1] - cor[1][1] == 0:
                    if cor[0][0] == grid_pos[i][0][0] or cor[0][0] == grid_pos[i][1][0]:
                        minx = min(cor[0][1], cor[1][1])
                        maxx = max(cor[0][1], cor[1][1])
                        if minx < grid_pos[i][0][1] < grid_pos[i][2][1] < maxx:
                            cen_edge[i].append(edge)
                            weight[i] += edge_dict[edge]
                    else:
                        u1 = cor[0][0]
                        v1 = grid_pos[i][0][1]
                        u2 = cor[0][0]
                        v2 = grid_pos[i][2][1]
                        if (grid_pos[i][0][0] < u1 < grid_pos[i][1][0] or grid_pos[i][0][1] < v1 < grid_pos[i][2][1]) and (cor[0][0] < u1 < cor[1][0] or cor[0][1] < v1 < cor[1][1])  or \
                           (grid_pos[i][0][0] < u2 < grid_pos[i][1][0] or grid_pos[i][0][1] < v2 < grid_pos[i][2][1]) and (cor[0][0] < u2 < cor[1][0] or cor[0][1] < v2 < cor[1][1]):
                            cen_edge[i].append(edge)
                            weight[i] += edge_dict[edge]

                elif cor[1][0] - cor[0][0] == 0:
                    if cor[0][1] == grid_pos[i][0][1] or cor[0][1] == grid_pos[i][2][1]:
                        minx = min(cor[0][0], cor[1][0])
                        maxx = max(cor[0][0], cor[1][0])
                        if minx < grid_pos[i][0][0] < grid_pos[i][1][0] < maxx:
                            cen_edge[i].append(edge)
                            weight[i] += edge_dict[edge]
                    else:
                        u1 = grid_pos[i][0][0]
                        v1 = cor[0][1]
                        u2 = grid_pos[i][1][0]
                        v2 = cor[0][1]
                        if (grid_pos[i][0][0] < u1 < grid_pos[i][1][0] or grid_pos[i][0][1] < v1 < grid_pos[i][2][1]) and (cor[0][0] < u1 < cor[1][0] or cor[0][1] < v1 < cor[1][1])  or \
                           (grid_pos[i][0][0] < u2 < grid_pos[i][1][0] or grid_pos[i][0][1] < v2 < grid_pos[i][2][1]) and (cor[0][0] < u2 < cor[1][0] or cor[0][1] < v2 < cor[1][1]):
                            cen_edge[i].append(edge)
                            weight[i] += edge_dict[edge]
                else:
                    slope = (cor[1][1] - cor[0][1]) / (cor[1][0] - cor[0][0])  # 斜率
                    intercept = cor[0][1] - slope * cor[0][0]  # 截距

                    ver_x1 = grid_pos[i][0][0]
                    ver_y1 = slope * ver_x1 + intercept

                    ver_x2 = grid_pos[i][1][0]
                    ver_y2 = slope * ver_x2 + intercept

                    ver_y3 = grid_pos[i][0][1]
                    ver_x3 = (ver_y3 - intercept)/slope

                    ver_y4 = grid_pos[i][2][1]
                    ver_x4 = (ver_y4 - intercept)/slope

                    min_x_cor = min(cor[0][0], cor[1][0])
                    max_x_cor = max(cor[0][0], cor[1][0])
                    min_y_cor = min(cor[0][1], cor[1][1])
                    max_y_cor = max(cor[0][1], cor[1][1])

                    min_x_squa = min(grid_pos[i][0][0], grid_pos[i][1][0])
                    max_x_squa = max(grid_pos[i][0][0], grid_pos[i][1][0])
                    min_y_squa = min(grid_pos[i][0][1], grid_pos[i][2][1])
                    max_y_squa = max(grid_pos[i][0][1], grid_pos[i][2][1])


                    if ((min_x_cor < ver_x1 < max_x_cor or min_y_cor < ver_y1 < max_y_cor) and (min_x_squa < ver_x1 < max_x_squa or min_y_squa < ver_y1 < max_y_squa)) or \
                       ((min_x_cor < ver_x2 < max_x_cor or min_y_cor < ver_y2 < max_y_cor) and (min_x_squa < ver_x2 < max_x_squa or min_y_squa < ver_y2 < max_y_squa)) or \
                       ((min_x_cor < ver_x3 < max_x_cor or min_y_cor < ver_y3 < max_y_cor) and (min_x_squa < ver_x3 < max_x_squa or min_y_squa < ver_y3 < max_y_squa)) or \
                       ((min_x_cor < ver_x4 < max_x_cor or min_y_cor < ver_y4 < max_y_cor) and (min_x_squa < ver_x4 < max_x_squa or min_y_squa < ver_y4 < max_y_squa)):
                        cen_edge[i].append(edge)
                        weight[i] += edge_dict[edge]
                    else:
                        continue
    return cen_edge, weight



def CommunicabilityBetweenness(net, grid, pos):
    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())
    grid_pos = list(grid.values())
    cen_dict = nx.communicability_betweenness_centrality(net)
    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += cen_dict[j]
    return cen_node, weight




def KatzCentrality(net, grid, pos):

    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())  # 网格索引
    grid_pos = list(grid.values())  # 网格四个点坐标
    cen_dict = nx.katz_centrality_numpy(net)

    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += cen_dict[j]

    return cen_node, weight


def HarmonicCentrality(net, grid, pos):

    node_list = nx.nodes(net)
    cen_node, weight = {}, {}
    grid_index = list(grid.keys())  # 网格索引
    grid_pos = list(grid.values())  # 网格四个点坐标
    cen_dict = nx.harmonic_centrality(net)

    for i in grid_index:
        weight[i] = 0
        cen_node[i] = []
        for j in node_list:
            if (grid_pos[i][0][0] <= pos[j][0] <= grid_pos[i][1][0] and
                    grid_pos[i][0][1] <= pos[j][1] <= grid_pos[i][2][1]):
                cen_node[i].append(j)
                weight[i] += cen_dict[j]

    return cen_node, weight



def Generate_Grid_Feature(g, Grid, node_positions):
    NODES_LIST = list(range(0, len(Grid)))

    weight_degree, degree_dict = DegreeCentrality(g, Grid, node_positions)
    degree_list = np.array([degree_dict[i] for i in NODES_LIST])[:, None]  # [:, None] 将一个一维数组转换为一个二维列向量
    degree_list = degree_list / np.max(degree_list)

    weight_averagedegree_dict, averagedegree_dict = AverageDegree(g, Grid, node_positions)
    averagedegree_list = np.array([averagedegree_dict[i] for i in NODES_LIST])[:, None]
    averagedegree_list = averagedegree_list / np.max(averagedegree_list)

    weight_cluster, cluster_dict = ClusteringCoefficient(g, Grid, node_positions)
    cluster_list = np.array([cluster_dict[i] for i in NODES_LIST])[:, None]
    cluster_list = cluster_list / np.max(cluster_list)

    weight_numedge, numedge_dict = Numedge(g, Grid, node_positions)
    numedge_list = np.array([numedge_dict[i] for i in NODES_LIST])[:, None]
    numedge_list = numedge_list / np.max(numedge_list)


    # A3, secondneighbor_dict = HighOrderNumNodes(g, Grid, node_positions)
    # secondneighbor_list = np.array([secondneighbor_dict[i] for i in NODES_LIST])[:, None]
    # secondneighbor_list = secondneighbor_list / np.max(secondneighbor_list)

    # A4, betweenness_dict = BetweennessCentrality(g, Grid, node_positions)
    # betweenness_list = np.array([betweenness_dict[i] for i in NODES_LIST])[:, None]
    # betweenness_list = betweenness_list / np.max(betweenness_list)

    # A5, closeness_dict = K_CoreCentrality(g, Grid, node_positions)
    # K_Core_list = np.array([closeness_dict[i] for i in NODES_LIST])[:, None]
    # K_Core_list = K_Core_list / np.max(K_Core_list)

    # A6, eigenvector_dict = EigenvectorCentrality(g, Grid, node_positions)
    # eigenvector_list = np.array([eigenvector_dict[i] for i in NODES_LIST])[:, None]
    # eigenvector_list = eigenvector_list / np.max(eigenvector_list)

    # A7, subgraph_dict = SubgraphCentrality(g, Grid, node_positions)
    # subgraph_list = np.array([subgraph_dict[i] for i in NODES_LIST])[:, None]
    # subgraph_list = subgraph_list / np.max(subgraph_list)

    # A8, pagerank_dict = PageRankCentrality(g, Grid, node_positions)
    # pagerank_list = np.array([pagerank_dict[i] for i in NODES_LIST])[:, None]
    # pagerank_list = pagerank_list / np.max(pagerank_list)


    # A11, CI_dict = CollectiveInfluence(g, Grid, node_positions)
    # CI_list = np.array([CI_dict[i] for i in NODES_LIST])[:, None]
    # CI_list = CI_list / np.max(CI_list)

    # A12, EdgeBC_dict = EdgeBetweenness(g, Grid, node_positions)
    # EdgeBC_list = np.array([EdgeBC_dict[i] for i in NODES_LIST])[:, None]
    # EdgeBC_list = EdgeBC_list / np.max(EdgeBC_list)

    # A13, CommunBC_dict = CommunicabilityBetweenness(g, Grid, node_positions)
    # CommunBC_list = np.array([CommunBC_dict[i] for i in NODES_LIST])[:, None]
    # CommunBC_list = CommunBC_list / np.max(CommunBC_list)

    # A14, Katz_dict = KatzCentrality(g, Grid, node_positions)
    # Katz_list = np.array([Katz_dict[i] for i in NODES_LIST])[:, None]
    # Katz_list = Katz_list / np.max(Katz_list)

    # A15, Harmonic_dict = HarmonicCentrality(g, Grid, node_positions)
    # Harmonic_list = np.array([Harmonic_dict[i] for i in NODES_LIST])[:, None]
    # Harmonic_list = Harmonic_list / np.max(Harmonic_list)


    # Grid_features = np.concatenate((degree_list, averagedegree_list, secondneighbor_list, betweenness_list, closeness_list,
    #                                       eigenvector_list, subgraph_list, pagerank_list, numedge_list, cluster_list, CI_list,
    #                                       EdgeBC_list, CommunBC_list, Katz_list, Harmonic_list), axis=1)


    Grid_features = np.concatenate((degree_list, averagedegree_list, cluster_list, numedge_list,), axis=1)

    Grid_features[np.isnan(Grid_features)] = 0

    return Grid_features










#
# seed = 5
# g = nx.barabasi_albert_graph(n=10, m=2, seed = seed)
# # g = nx.Graph()
# # g.add_nodes_from([0,1,2,3,4,5,6,7,8,9])
# # g.add_edges_from([(0,7),(1,2),(1,3),(2,5),(5,7),(2,4),(2,6),(6,7),(4,5),(7,8),(3,8),(6,9)])
# g.remove_nodes_from(list(nx.isolates(g)))  # 连通
# g.remove_edges_from(nx.selfloop_edges(g))  # 无自环
# # num_nodes = len(g.nodes)
# random_seed = 2 # 随机种子
# layout = nx.random_layout(g, seed = random_seed)  # 随机布局
# node_coordinate = {node: list(round(coord, 4) for coord in layout[node]) for node in g.nodes()} # 获取每个节点的坐标，四舍五入保留四位小数
# # node_coordinate = {0:[0.14,0.9],1:[0.2,0.2],2:[0.3,0.2],3:[0.15,0.5],4:[0.48,0.78],5:[0.8,0.5],6:[0.48,0.7],7:[0.7,0.8],8:[0.4,0.9],9:[0.65,0.88]}
#
# Grid_with_index = CreateGrid(interval=1/5)
# print("创建的网络字典：", Grid_with_index)
# Cen_node, Weight = AverageDegree(g, Grid_with_index, node_coordinate)
#
# Grid_features = Generate_Grid_Feature(g, Grid_with_index, node_coordinate)
# print(Grid_features)

#
#
#
# if __name__ == "__main__":
#     plt.figure(figsize=(6, 6))
#     plt.title("Spatial Network")
#     # plt.xlabel("X")
#     # plt.ylabel("Y")
#     plt.xlim(-0.05, 1.05)
#     plt.ylim(-0.05, 1.05)
#     plt.xticks(np.arange(0, 1.1, 0.25))
#     plt.yticks(np.arange(0, 1.1, 0.25))
#     plt.grid(True)
#     random.seed(0)
#     seed = 0
#     g = nx.barabasi_albert_graph(10, m=2, seed=0)
#     g.remove_nodes_from(list(nx.isolates(g)))  # 连通
#     g.remove_edges_from(nx.selfloop_edges(g))  # 无自环
#
#     random_seed = 7  # 随机种子
#     layout = nx.random_layout(g, seed=random_seed)  # 随机布局
#     node_positions = {node: list(round(coord, 4) for coord in layout[node]) for node in g.nodes()}
#
#     # 嵌入节点到网格中
#     for node, position in node_positions.items():
#         x = position[0]
#         y = position[1]
#         plt.scatter(x, y, color='blue', s=10)  # 绘制节点
#         for neighbor in g.neighbors(node):
#             neighbor_pos = node_positions[neighbor]
#             plt.plot([x, neighbor_pos[0]], [y, neighbor_pos[1]], color='g', linewidth=0.1)
#         # 可以根据需要添加节点标签
#         plt.text(x, y, str(node), fontsize=12, ha='right', va='bottom')
#
#     # 在指定格点绘制半径为0.2的红色圆
#     circle_center = (0.5, 0.75) # 圆心的坐标，例如在中间位置（0.5, 0.5）
#     circle_radius = 0.1  # 圆的半径
#     red_circle = plt.Circle(circle_center, circle_radius, color='red', alpha=0.5)  # 创建红色圆，alpha 控制透明度
#
#     # 将红色圆添加到当前绘图中
#     plt.gca().add_patch(red_circle)
#
#     interval = 1 / 4  # 相邻两个格点的间隔
#     part = int(1 / interval)  # 划分
#     Grid = [[round(interval * m, 4), round(interval * n, 4)] for m in range(part + 1) for n in
#             range(part + 1)]  # 生成一个 part × part 的二维网格
#     # print("网格坐标：", list(range(0, len(Grid))))
#     # print(list(g.nodes()))
#     R = 0.1  # 瓦解圆半径
#     dim = part + 1  # 特征矩阵维数
#
#     A1, B1 = DegreeCentrality(g, node_positions, Grid, R)
#     A2, B2 = AverageDegree(g, node_positions, Grid, R)
#     A3, B3 = HighOrderNumNodes(g, node_positions, Grid, R)
#     A4, B4 = BetweennessCentrality(g, node_positions, Grid, R)
#     A5, B5 = ClosenessCentrality(g, node_positions, Grid, R)
#     A6, B6 = EigenvectorCentrality(g, node_positions, Grid, R)
#     A7, B7 = SubgraphCentrality(g, node_positions, Grid, R)
#     A8, B8 = PageRankCentrality(g, node_positions, Grid, R)
#     A9, B9 = Numedge(g, node_positions, Grid, R)
#     A10, B10 = ClusteringCoefficient(g, node_positions, Grid, R)


    # print(A1)
    # print(B1.values())
    # print(A2)
    # print(B2.values())
    # print(A3)
    # print(B3)
    # print(A4)
    # print(B4)
    # print(A5)
    # print(B5)
    # print(A6)
    # print(B6)
    # print(A7)
    # print(B7)
    # print(A8)
    # print(B8)
    # print(A9)
    # print(B9)
    # print(A10)
    # print(B10)
    # plt.show()

    # Grid_Feature = Generate_Grid_Feature(Grid)
    # print(Grid_Feature.shape)
    # print('第一列:', Grid_Feature[:,1])



    # '''读取网络网络'''
    # file = r'D:\Python_Projects\Paper2-Network-Disintegration\Real-World-Networks\1-Fiber-Data.xlsx'
    # wb = xl.load_workbook(file)
    # ws_node, ws_link = wb['node'], wb['link']
    # row_link, row_node = ws_link.max_row, ws_node.max_row
    # fried_edge = list(ws_link.iter_rows(min_col=1, max_col=2, min_row=2, max_row=row_link, values_only=True))
    # fried_node = list(ws_node.iter_rows(min_col=1, max_col=3, min_row=2, max_row=row_node, values_only=True))
    # G = nx.Graph()
    # for i in fried_node:
    #     G.add_node(i[0])
    # for i in fried_edge:
    #     G.add_edge(i[0], i[1])
    # x_all, y_all = [i[1] for i in fried_node], [i[2] for i in fried_node]
    # xcor_min, xcor_max = min(x_all), max(x_all)
    # xcor = xcor_max - xcor_min
    # ycor_min, ycor_max = min(y_all), max(y_all)
    # ycor = ycor_max - ycor_min
    # G_pos = {}  # 节点的归一化位置坐标
    # for i in fried_node:
    #     G_pos[i[0]] = list((np.array([i[1], i[2]]) - np.array([xcor_min, ycor_min])) / np.array([xcor, ycor]))  # 计算每个节点的归一化位置
    #
    # # nx.draw(G, pos=G_pos)
    # # plt.show()
    #
    # print('原始网络大小为：', nx.number_of_nodes(G))
    # print('节点归一化位置坐标：', G_pos)
    # nodes = []  # 存储孤立结点并删除
    # for node in nx.isolates(G):
    #     nodes.append(node)
    #     del G_pos[node]
    # G.remove_nodes_from(nodes)
    # size = nx.number_of_nodes(G)
    # print('删除孤立结点后网络大小为：', size)
    #
    # lcc_init, nc_init = cal_measure(G)
    # # for index, its in enumerate([1, 5, 10, 15, 20]):  # 获取每个元素的索引和值
    # # its =
    # R = 1 / 4      # 0.01  0.05  0.1  0.15  0.2
    # part = int(1 / R)  # 分割块数
    # # part = 30
    # Grid = [[round(R * m, 4), round(R * n, 4)] for m in range(part + 1) for n in range(part + 1)]  # 生成一个 part × part 的二维网格
    # r = 0.1
    # lcc1, nc1 = [], []
    # lcc2, nc2 = [], []
    # lcc3, nc3 = [], []
    # lcc4, nc4 = [], []
    # lcc5, nc5 = [], []
    # for n in range(1, 11):
    #     G_copy1, G_pos_copy1 = copy.deepcopy(G), copy.deepcopy(G_pos)
    #     G_copy2, G_pos_copy2 = copy.deepcopy(G), copy.deepcopy(G_pos)
    #     G_copy3, G_pos_copy3 = copy.deepcopy(G), copy.deepcopy(G_pos)
    #     G_copy4, G_pos_copy4 = copy.deepcopy(G), copy.deepcopy(G_pos)
    #     G_copy5, G_pos_copy5 = copy.deepcopy(G), copy.deepcopy(G_pos)
    #
    #
    #     G_copy1 = DegreeCentrality(G_copy1, G_pos_copy1, Grid, r, num=n)
    #     G_copy2 = BetweennessCentrality(G_copy2, G_pos_copy2, Grid, r, num=n)
    #     G_copy3 = ClosenessCentrality(G_copy3, G_pos_copy3, Grid, r, num=n)
    #     G_copy4 = Numedge(G_copy4, G_pos_copy4, Grid, r, num=n)
    #     G_copy5 = region_center(G_copy5, G_pos_copy5, Grid, r, num=n)
    #
    #
    #     lcc_after1, nc_after1 = cal_measure(G_copy1)
    #     lcc1.append((lcc_init - lcc_after1) / lcc_init)
    #     nc1.append((nc_init - nc_after1) / nc_init)
    #
    #     lcc_after2, nc_after2 = cal_measure(G_copy2)
    #     lcc2.append((lcc_init - lcc_after2) / lcc_init)
    #     nc2.append((nc_init - nc_after2) / nc_init)
    #
    #     lcc_after3, nc_after3 = cal_measure(G_copy3)
    #     lcc3.append((lcc_init - lcc_after3) / lcc_init)
    #     nc3.append((nc_init - nc_after3) / nc_init)
    #
    #     lcc_after4, nc_after4 = cal_measure(G_copy4)
    #     lcc4.append((lcc_init - lcc_after4) / lcc_init)
    #     nc4.append((nc_init - nc_after4) / nc_init)
    #
    #     lcc_after5, nc_after5 = cal_measure(G_copy5)
    #     lcc5.append((lcc_init - lcc_after5) / lcc_init)
    #     nc5.append((nc_init - nc_after5) / nc_init)
    #
    #
    # print("半径：", r)
    # print('lcc1为：', lcc1)
    # print('lcc1为：', lcc2)
    # print('lcc1为：', lcc3)
    # print('lcc1为：', lcc4)
    # print('lcc1为：', lcc5)
    # # print('nc1为：', nc1)



    # file = r'D:\Python_Projects\Paper2-Network-Disintegration\Real-World-Networks\1-Fiber-Result.xlsx'
    # wb = xl.load_workbook(file)
    # ws = wb['Degree_Centrality']
    # for p in range(len(lcc)):
    #     ws.cell(row=51 + p, column=3 + index).value = lcc[p]
    # for p in range(len(nc)):
    #     ws.cell(row=51 + p, column=9 + index).value = nc[p]
    # wb.save(file)
